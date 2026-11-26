"""Synthetic D05-D07, migration, typed catalog and read-only readiness evidence."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import tifffile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from lumacam_pipeline.catalog import setting_catalog, validate_config, require_valid_config
from lumacam_pipeline.config import (initialize_config, load_config, save_config,
    migration_preview, migrate_config, discover_project_config)
from lumacam_pipeline.preflight import preflight_processing, preflight_visualization
from lumacam_pipeline.cli import main
from lumacam_pipeline.section import PipelineSession, PipelineSection, SectionOutcome, SectionState
from lumacam_pipeline.visualization import open_visualization, save_visualization_settings


def snapshot(root):
    return {str(path.relative_to(root)):(path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest())
            for path in root.rglob('*') if path.is_file()}


class ConfigurationV3Tests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(); self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.images = self.root/'inputs'; self.images.mkdir()
        for index in range(2):
            tifffile.imwrite(self.images/f'frame_{index}.tiff',np.full((4,5),index+1,dtype=np.float32),metadata=None)

    def values(self):
        return {'project':{'data_path':str(self.images),'variant':''},'corrections':{'enabled':False},'reports':{'enabled':False}}

    def test_catalog_has_typed_units_inference_source_and_actions(self):
        spec = setting_catalog()['timing.beam_max_interval_seconds']
        self.assertEqual(spec['type'],'number'); self.assertEqual(spec['unit'],'s')
        self.assertEqual(spec['inference_class'],'user-required')
        self.assertTrue(spec['source']); self.assertIn('validation',spec)
        with redirect_stdout(io.StringIO()) as output: self.assertEqual(main(['catalog','--kind','actions']),0)
        self.assertIn('images',json.loads(output.getvalue())['actions'])

    def test_unknown_actions_keys_sections_and_malformed_bool_fail(self):
        cases = [({'corrections':{'enabledd':True}},'UNKNOWN_SETTING'),
                 ({'custom':{'options':{}}},'UNKNOWN_SECTION'),
                 ({'background':{'enabled':'flase'}},'INVALID_BOOLEAN'),
                 ({'background':{'enabled':1}},'INVALID_BOOLEAN')]
        for config,code in cases:
            with self.subTest(config=config): self.assertIn(code,{row['code'] for row in validate_config(config)})
        self.assertIn('UNKNOWN_ACTION',{row['code'] for row in validate_config({},actions=['typo'])})
        target=self.root/'bad.ini'
        with self.assertRaisesRegex(ValueError,'UNKNOWN_SECTION'): save_config(target,'exsitu',{'custom':{}})
        self.assertFalse(target.exists())

    def test_ini_malformed_boolean_rejected_without_rewriting(self):
        path=self.root/'legacy.ini'; path.write_text('[pipeline]\npreset=exsitu\n[background]\nenabled=flase\n')
        original=path.read_bytes()
        with self.assertRaisesRegex(ValueError,'INVALID_BOOLEAN'):load_config(path)
        self.assertEqual(path.read_bytes(),original)

    def test_atomic_failure_keeps_original_and_removes_temp(self):
        path=self.root/'settings.ini'; save_config(path,'exsitu',{'project':{'variant':'old'}})
        original=path.read_bytes()
        with patch('lumacam_pipeline.config.os.replace',side_effect=OSError('injected replace failure')):
            with self.assertRaisesRegex(OSError,'injected'):save_config(path,'exsitu',{'project':{'variant':'new'}})
        self.assertEqual(path.read_bytes(),original)
        self.assertEqual(list(self.root.glob('.settings.ini.*.tmp')),[])

    def test_failed_fsync_keeps_original(self):
        path=self.root/'settings.ini'; save_config(path,'exsitu',self.values()); original=path.read_bytes()
        with patch('lumacam_pipeline.config.os.fsync',side_effect=OSError('injected fsync failure')):
            with self.assertRaises(OSError):save_config(path,'exsitu',{'project':{'variant':'new'}})
        self.assertEqual(path.read_bytes(),original)

    def test_initialization_explicit_defaults_and_provenance_roundtrip(self):
        path=self.root/'new.ini'; values=initialize_config(path,'exsitu',values=self.values())
        self.assertFalse(values['background']['clip_negatives'])
        self.assertEqual(values['synchronization']['tolerance_seconds'],30)
        _,saved=load_config(path)
        self.assertEqual(saved.schema_version,3); self.assertEqual(saved.policy_version,'portable-v3')
        self.assertFalse(saved.migration_required); self.assertEqual(saved.origins['project.data_path'],'user_config')
        self.assertEqual(saved,values)

    def test_legacy_preview_no_writes_and_explicit_backup_migration(self):
        path=self.root/'old.ini'; path.write_text('[pipeline]\npreset=exsitu\n[project]\ndata_path=100%data\n')
        # Literal percent is escaped according to existing INI contract.
        path.write_text(path.read_text().replace('100%','100%%'))
        before=snapshot(self.root); preview=migration_preview(path)
        self.assertTrue(preview['migration_required']); self.assertTrue(preview['effective_settings']['background']['clip_negatives'])
        self.assertEqual(preview['origins']['project.data_path'],'legacy_config'); self.assertEqual(snapshot(self.root),before)
        with self.assertRaisesRegex(ValueError,'MATCH_TOLERANCE_REQUIRED'):migrate_config(path)
        original=path.read_bytes(); migrate_config(path,decisions={'synchronization':{'tolerance_seconds':12}})
        self.assertEqual(path.with_name(path.name+'.bak').read_bytes(),original)
        _,values=load_config(path); self.assertFalse(values.migration_required)
        self.assertEqual(values['synchronization']['tolerance_seconds'],12)
        self.assertEqual(values.origins['synchronization.tolerance_seconds'],'migration_user_decision')

    def test_discover_failure_preserves_existing_and_no_backup(self):
        path=self.root/'main.ini';save_config(path,'exsitu',self.values()); before=snapshot(self.root)
        bad=self.values();bad['project']['data_path']=str(self.root/'absent')
        with self.assertRaises((ValueError,OSError)):discover_project_config(path,'exsitu',bad,existing='replace')
        self.assertEqual(snapshot(self.root),before)
        bad=self.values();bad['project']['product_kinds']='absent_product_kind'
        with self.assertRaises(ValueError):discover_project_config(path,'exsitu',bad,existing='replace')
        self.assertEqual(snapshot(self.root),before)

    def test_discover_requires_resume_or_explicit_replace_with_backup(self):
        path=self.root/'main.ini';save_config(path,'exsitu',self.values());original=path.read_bytes()
        with self.assertRaisesRegex(FileExistsError,'CONFIG_EXISTS'):discover_project_config(path,'exsitu',self.values())
        discover_project_config(path,'exsitu',self.values(),existing='resume');self.assertEqual(path.read_bytes(),original)
        discover_project_config(path,'exsitu',self.values(),existing='replace')
        self.assertEqual(path.with_name(path.name+'.bak').read_bytes(),original)

    def test_process_readiness_reads_selected_inputs_and_writes_nothing(self):
        before=snapshot(self.root)
        with patch.object(PipelineSession,'run',side_effect=AssertionError('preflight ran an action')):
            report=preflight_processing('exsitu',self.values(),['project','images','average'])
        self.assertTrue(report['valid'],report['issues']);self.assertEqual(len(report['selected_sources']),2)
        self.assertTrue(report['output_targets']); self.assertEqual(snapshot(self.root),before)
        self.assertFalse((self.root/'analysis').exists())

    def test_process_preflight_fails_unreadable_selected_source(self):
        (self.images/'broken.tiff').write_bytes(b'not a tiff')
        before=snapshot(self.root); report=preflight_processing('exsitu',self.values(),['project','images'])
        self.assertFalse(report['valid']);self.assertIn('INPUT_UNREADABLE',{row['code'] for row in report['issues']})
        self.assertEqual(snapshot(self.root),before)

    def test_explicit_partial_readiness_fixes_successful_inventory(self):
        (self.images/'broken.tiff').write_bytes(b'not a tiff')
        values=self.values();values['images']={'allow_partial':True}
        before=snapshot(self.root)
        report=preflight_processing('exsitu',values,['project','images'])
        self.assertTrue(report['valid'],report['issues']);self.assertTrue(report['incomplete'])
        self.assertEqual(len(report['successful_sources']),2);self.assertEqual(len(report['selected_sources']),3)
        self.assertEqual(len(report['excluded_sources']),1);self.assertEqual(snapshot(self.root),before)

    def test_process_and_batch_validate_only_cli_are_read_only(self):
        path=self.root/'config.ini'; initialize_config(path,'exsitu',values=self.values())
        before=snapshot(self.root)
        # A plain image directory supports a single processing session. Batch
        # execution requires a proposal layout even if the frame decodes.
        cases = [(['process','--sections','project','images','--validate-only'], 0),
                 (['process-batch','--experiments',self.images.name,'--sections','images','--validate-only'], 1),
                 (['process-batch','--experiments',self.images.name,'--sections','images'], 1)]
        for command, expected in cases:
            with redirect_stdout(io.StringIO()) as output:
                status=main(['--config',str(path),*command])
            report = json.loads(output.getvalue())
            self.assertEqual(status, expected, report)
            self.assertTrue(report['read_only'])
            self.assertEqual(report['valid'], expected == 0)
            if expected:
                self.assertIn('No supported LumaCam proposal layout', report['issues'][-1]['message'])
            self.assertEqual(snapshot(self.root),before)

    def test_ec_readiness_validates_time_origin_without_writes(self):
        path=self.root/'ec.txt';path.write_text('time/s\tEwe/V\t<I>/mA\n0\t.2\t-5\n1\t.3\t-5\n')
        values={'electrochemistry':{'enabled':True,'path':str(path)}}
        before=snapshot(self.root)
        report=preflight_visualization(self.images,config=values,sections=['electrochemistry'])
        self.assertFalse(report['valid']);self.assertIn('EC_TIME_ORIGIN_REQUIRED',{row['code'] for row in report['issues']})
        values['electrochemistry']['time_origin']='2026-01-01T00:00:00Z'
        ready=preflight_visualization(self.images,config=values,sections=['electrochemistry'])
        self.assertTrue(ready['valid'],ready['issues']);self.assertEqual(ready['input_evidence']['electrochemistry']['points'],2)
        self.assertEqual(snapshot(self.root),before)

    def test_corrected_reference_uses_shared_readonly_science_adapter(self):
        values=self.values(); values['corrections']={'enabled':True,'prepared_reference_path':str(self.images/'frame_0.tiff')}
        from lumacam_pipeline.time_contract import ContractError
        before=snapshot(self.root)
        with patch('lumacam_pipeline.prepared_inputs.validate_processing_correction_inputs',
                   side_effect=ContractError('EXPOSURE_TARGET_MISMATCH','reference/sample differ')) as adapter:
            report=preflight_processing('exsitu',values,['project','corrections','images'])
        adapter.assert_called_once();self.assertIn('EXPOSURE_TARGET_MISMATCH',{row['code'] for row in report['issues']})
        self.assertEqual(snapshot(self.root),before)

    def test_preflight_missing_enabled_reference_and_beam_declaration(self):
        values=self.values();values['corrections']={'enabled':True,'reference_enabled':True}
        report=preflight_processing('exsitu',values,['project','corrections','images'])
        self.assertIn('REFERENCE_REQUIRED',{row['code'] for row in report['issues']})
        values['corrections']={'enabled':True,'beam_enabled':True,'beamhistory_path':'beam.csv'}
        report=preflight_processing('exsitu',values,['project','corrections','images'])
        self.assertIn('BEAM_INTERVAL_REQUIRED',{row['code'] for row in report['issues']})

    def test_visualize_validate_only_cli_and_api_create_no_profile(self):
        before=snapshot(self.root)
        with patch.object(PipelineSession,'run',side_effect=AssertionError('preflight ran an action')):
            report=preflight_visualization(self.images,config={'reports':{'enabled':False}},sections=['selection','image_plot'])
        self.assertTrue(report['valid'],report['issues']);self.assertEqual(snapshot(self.root),before)
        with redirect_stdout(io.StringIO()) as output:
            status=main(['--preset','exsitu','visualize','--input',str(self.images),'--validate-only'])
        self.assertEqual(status,0,output.getvalue());self.assertTrue(json.loads(output.getvalue())['read_only'])
        self.assertEqual(snapshot(self.root),before)

    def test_visualize_preflight_rejects_missing_dependency_without_running_it(self):
        before=snapshot(self.root)
        report=preflight_visualization(self.images,sections=['image_plot'])
        self.assertFalse(report['valid']);self.assertIn('PREREQUISITE_REQUIRED',{row['code'] for row in report['issues']})
        self.assertEqual(snapshot(self.root),before)

    def test_gui_roundtrip_preserves_untouched_output_specific_settings(self):
        from lumacam_pipeline.visualization_gui import VisualizationGUI
        settings={'reports':{'enabled':False},'image_plot':{'dpi':121,'cmap':'viridis'},
                  'individual_image_plots':{'dpi':222,'cmap':'magma','format':'pdf','vmin':2.,'enabled':False},
                  'image_video':{'dpi':83,'fps':7.,'cmap':'gray','vmax':19.},
                  'combined_video':{'fps':4.,'dpi':77,'vmin':-3.},'nci_event_outputs':{'dpi':111}}
        session=open_visualization(self.images,config=settings); path=save_visualization_settings(session)
        gui=VisualizationGUI();gui.config_path.value=str(path);gui.load()
        before={name:dict(gui.session.config[name]) for name in settings if name!='reports'}
        gui.save()
        for name,expected in before.items():self.assertEqual(gui.session.config[name],expected,name)
        gui.dpi.value='155';gui.save()
        for name,expected in before.items():
            if name!='image_plot':self.assertEqual(gui.session.config[name],expected,name)
        self.assertEqual(gui.session.config['image_plot']['dpi'],155)

    def test_required_settings_failure_blocks_processing_section(self):
        from lumacam_pipeline.processing import create_processing_session
        session=create_processing_session('exsitu',self.values())
        session.artifacts.put('results_dir',self.root/'result','fixture')
        session.artifacts.put('source_products',[],'fixture'); session.artifacts.put('dataset',object(),'fixture')
        with (patch('lumacam_pipeline.sections.images.validate_image_declarations',return_value={}),
              patch('lumacam_pipeline.config.save_config',side_effect=OSError('settings denied')),
              patch.object(session.sections['images'],'run',side_effect=AssertionError('action ran'))):
            outcome=session.run('images')
        self.assertEqual(outcome.state,SectionState.FAILED);self.assertIn('settings denied',outcome.message)

    def test_gui_settings_failure_blocks_action_dispatch(self):
        from lumacam_pipeline.gui import LumacamPipelineGUI
        gui=LumacamPipelineGUI('exsitu',workspace='processing')
        with patch.object(gui,'_save_automatic_proposal_config',side_effect=OSError('settings denied')),patch.object(gui.session,'run') as action:
            with redirect_stdout(io.StringIO()) as output:gui._run('images')
        action.assert_not_called();self.assertIn('CONFIG_SAVE_REQUIRED',output.getvalue())

    def test_readiness_rejects_semantic_setting_ranges(self):
        for values in ({'images':{'frames_per_merge':0}},{'image_measurements':{'trim_fraction':.5}},
                       {'image_plot':{'dpi':-1}}):
            self.assertIn('INVALID_RANGE',{row['code'] for row in validate_config(values)})

    def test_background_count_is_validated_only_when_selection_uses_it(self):
        shared={'background':{'source_mode':'shared','background_path':str(self.images/'frame_0.tiff'),'n_images':0}}
        self.assertEqual(validate_config(shared),[])
        shared['background']['source_mode']='auto'
        self.assertEqual(validate_config(shared),[])
        for mode in ('first_frames','auto'):
            values={'background':{'source_mode':mode,'background_path':'','n_images':0}}
            self.assertIn('INVALID_RANGE',{row['code'] for row in validate_config(values)})

    def test_existing_manifest_snapshot_is_not_presaved_before_failed_action(self):
        from lumacam_pipeline.processing import create_processing_session
        from lumacam_pipeline.handover import MANIFEST
        session=create_processing_session('exsitu',self.values())
        result=self.root/'completed';(result/MANIFEST).parent.mkdir(parents=True)
        (result/MANIFEST).write_text('{}')
        snapshot_path=result/'processing/config_used.ini';snapshot_path.write_bytes(b'original snapshot')
        session.artifacts.put('results_dir',result,'fixture')
        session.artifacts.put('source_products',[],'fixture');session.artifacts.put('dataset',object(),'fixture')
        failed=SectionOutcome('images',SectionState.FAILED,'injected numerical failure')
        with (patch('lumacam_pipeline.sections.images.validate_image_declarations',return_value={}),
              patch('lumacam_pipeline.config.save_config') as save,
              patch.object(session.sections['images'],'run',return_value=failed)):
            outcome=session.run('images')
        save.assert_not_called();self.assertEqual(outcome.state,SectionState.FAILED)
        self.assertEqual(snapshot_path.read_bytes(),b'original snapshot')

    def test_missing_scientific_declaration_blocks_before_first_snapshot(self):
        from lumacam_pipeline.processing import create_processing_session
        from lumacam_pipeline.time_contract import ContractError
        values=self.values();values['corrections']={'enabled':True,'beam_enabled':True,
            'beamhistory_path':str(self.root/'beam.csv'),'reference_beam_integral_per_minute':60}
        values['timing']={'beam_max_interval_seconds':30}
        session=create_processing_session('exsitu',values)
        session.artifacts.put('results_dir',self.root/'new-result','fixture')
        session.artifacts.put('dataset',object(),'fixture');session.artifacts.put('source_products',[],'fixture')
        before=snapshot(self.root)
        with (patch('lumacam_pipeline.prepared_inputs.validate_processing_correction_inputs',
                   side_effect=ContractError('COUNT_WINDOW_IDENTITY_REQUIRED','missing declaration')),
              patch('lumacam_pipeline.config.save_config') as save):
            outcome=session.run('corrections')
        self.assertEqual(outcome.state,SectionState.FAILED);save.assert_not_called()
        self.assertIn('COUNT_WINDOW_IDENTITY_REQUIRED',outcome.message)
        self.assertEqual(snapshot(self.root),before)

    def test_visualization_forwards_strict_decisions_and_handover_evidence(self):
        from lumacam_pipeline.handover import load_processed_images
        dataset=load_processed_images(self.images)
        groups=[[{'source_id':'first'}],[{'source_id':'second'}]]
        semantics=['exposure_centroid','trusted_existing_representative_timestamp']
        dataset.update(source_groups=groups,timestamp_semantics=semantics)
        config={'input':{'timestamp_folds':{'0':1},'quantity_kind':'generic_signal'}}
        with patch('lumacam_pipeline.visualization.load_processed_images',return_value=dataset) as load:
            session=open_visualization(self.images,config=config)
        self.assertEqual(load.call_args.kwargs['scientific_policy'],'v3')
        self.assertEqual(load.call_args.kwargs['timestamp_folds'],{'0':1})
        self.assertEqual(load.call_args.kwargs['quantity_kind'],'generic_signal')
        self.assertEqual(session.artifacts.require('image_source_groups'),groups)
        self.assertEqual(session.artifacts.require('image_timestamp_semantics'),semantics)

    def test_visualization_naive_dst_timestamp_requires_timezone_and_fold(self):
        path=self.root/'ambiguous.tiff'
        tifffile.imwrite(path,np.ones((4,5),np.float32),metadata=None,
            description='AcquisitionTime:2026-10-25T02:30:00')
        with self.assertRaisesRegex(ValueError,'TIMEZONE_REQUIRED'):open_visualization(path)
        with self.assertRaisesRegex(ValueError,'DST_AMBIGUOUS'):
            open_visualization(path,config={'input':{'timestamp_timezone':'Europe/Zurich'}})
        session=open_visualization(path,config={'input':{'timestamp_timezone':'Europe/Zurich','timestamp_folds':{'0':1}}})
        self.assertEqual(session.artifacts.require('image_times')[0].isoformat(),'2026-10-25T01:30:00+00:00')

    def test_actual_ec_failure_never_creates_profile_or_updates_existing_settings(self):
        ec=self.root/'ec.txt';ec.write_text('time/s\tEwe/V\t<I>/mA\n0\t.2\t-5\n1\t.3\t-5\n')
        values={'reports':{'enabled':False},'electrochemistry':{'enabled':True,'path':str(ec)}}
        session=open_visualization(self.images,config=values)
        before=snapshot(self.root)
        outcome=session.run('electrochemistry')
        self.assertEqual(outcome.state,SectionState.FAILED);self.assertIn('EC_TIME_ORIGIN_REQUIRED',outcome.message)
        self.assertEqual(snapshot(self.root),before)
        settings=save_visualization_settings(session);original=settings.read_bytes()
        session.config['electrochemistry'].update(capacity_semantics='resetting_counter',thickness_requested=True)
        before=snapshot(self.root)
        with patch.object(session.sections['electrochemistry'],'run',side_effect=AssertionError('numerical action ran')):
            outcome=session.run('electrochemistry')
        self.assertEqual(outcome.state,SectionState.FAILED);self.assertIn('FILE_BOUNDARY_REQUIRED',outcome.message)
        self.assertEqual(settings.read_bytes(),original);self.assertEqual(snapshot(self.root),before)

    def test_actual_cli_validates_later_ec_before_first_action_write(self):
        ec=self.root/'ec.txt';ec.write_text('time/s\tEwe/V\t<I>/mA\n0\t.2\t-5\n1\t.3\t-5\n')
        before=snapshot(self.root)
        command=['--preset','exsitu','visualize','--input',str(self.images),
            '--set','electrochemistry.enabled=true','--set','electrochemistry.path='+json.dumps(str(ec)),
            '--set','electrochemistry.capacity_semantics="resetting_counter"',
            '--sections','selection','electrochemistry','image_plot']
        with redirect_stdout(io.StringIO()) as output,patch.object(PipelineSession,'run',side_effect=AssertionError('action ran before readiness')):
            status=main(command)
        self.assertEqual(status,1,output.getvalue())
        self.assertIn('FILE_BOUNDARY_REQUIRED',{row['code'] for row in json.loads(output.getvalue())['issues']})
        self.assertEqual(snapshot(self.root),before)

    def test_actual_typo_and_missing_prerequisite_do_not_save_profile(self):
        session=open_visualization(self.images,config={'reports':{'enabled':False}})
        before=snapshot(self.root)
        outcome=session.run('image_plot')
        self.assertEqual(outcome.state,SectionState.FAILED);self.assertIn('PREREQUISITE_REQUIRED',outcome.message)
        self.assertEqual(snapshot(self.root),before)
        session.config['image_plot']['dp']=120
        outcome=session.run('selection')
        self.assertEqual(outcome.state,SectionState.FAILED);self.assertIn('UNKNOWN_SETTING',outcome.message)
        self.assertEqual(snapshot(self.root),before)

    def test_existing_session_readiness_is_nonmutating_and_simulates_producers(self):
        from copy import deepcopy
        from lumacam_pipeline.preflight import validate_visualization_session
        session=open_visualization(self.images,config={'reports':{'enabled':False}})
        config=deepcopy(session.config);names=session.artifacts.names();before=snapshot(self.root)
        with patch.object(PipelineSession,'run',side_effect=AssertionError('readiness dispatched action')):
            self.assertEqual(validate_visualization_session(session,['selection','image_plot']),[])
        self.assertEqual(session.config,config);self.assertEqual(session.artifacts.names(),names)
        self.assertEqual(snapshot(self.root),before)

    def test_inhomogeneity_has_own_quality_flags_without_dispatching_quality(self):
        for index in range(2):
            image=np.ones((20,20),np.float32);image[0,0]=1000
            tifffile.imwrite(self.images/f'frame_{index}.tiff',image,metadata=None)
        session=open_visualization(self.images,config={'reports':{'enabled':False}})
        with patch.object(session.sections['quality'],'run',side_effect=AssertionError('hidden quality action ran')):
            outcome=session.run('inhomogeneity')
        self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
        self.assertFalse(session.artifacts.has('frame_quality_table'));self.assertNotIn('quality',session.outcomes)
        self.assertIn('suspected_bright_outlier',session.artifacts.require('inhomogeneity_table').quality_flags.iloc[0])

    def test_actual_processing_dispatch_rejects_physical_sum_before_snapshot(self):
        from lumacam_pipeline.processing import create_processing_session
        values=self.values();values['images']={'frames_per_merge':2,'merge_method':'sum','quantity_kind':'reconstructed_counts'}
        session=create_processing_session('exsitu',values)
        session.artifacts.put('results_dir',self.root/'no-result','fixture')
        session.artifacts.put('source_products',[],'fixture');session.artifacts.put('dataset',object(),'fixture')
        # Trusted upstream quantity takes precedence over the configuration label.
        session.artifacts.put('image_quantity',{'kind':'calibrated_thickness','unit':'um'},'fixture')
        before=snapshot(self.root)
        with patch('lumacam_pipeline.config.save_config') as save,patch.object(session.sections['images'],'run',side_effect=AssertionError('derived action ran')):
            outcome=session.run('images')
        self.assertEqual(outcome.state,SectionState.FAILED);self.assertIn('QUANTITY_REDUCER_INCOMPATIBLE',outcome.message)
        save.assert_not_called();self.assertEqual(snapshot(self.root),before)

    def test_actual_processing_naive_timestamp_blocks_before_snapshot(self):
        from lumacam_pipeline.processing import create_processing_session
        tifffile.imwrite(self.images/'frame_0.tiff',np.ones((4,5),np.float32),metadata=None,
            description='AcquisitionTime:2026-10-25T02:30:00')
        session=create_processing_session('exsitu',self.values())
        self.assertEqual(session.run('project').state,SectionState.COMPLETED)
        before=snapshot(self.root)
        outcome=session.run('images')
        self.assertEqual(outcome.state,SectionState.FAILED);self.assertIn('TIMEZONE_REQUIRED',outcome.message)
        self.assertEqual(snapshot(self.root),before)

    def test_actual_explicit_centroid_missing_weights_blocks_before_snapshot(self):
        from lumacam_pipeline.processing import create_processing_session
        values=self.values();values['images']={'frames_per_merge':2,'merge_timestamp_policy':'exposure_centroid'}
        session=create_processing_session('exsitu',values)
        self.assertEqual(session.run('project').state,SectionState.COMPLETED)
        before=snapshot(self.root)
        outcome=session.run('images')
        self.assertEqual(outcome.state,SectionState.FAILED);self.assertIn('EXPOSURE_WEIGHTS_REQUIRED',outcome.message)
        self.assertEqual(snapshot(self.root),before)
        readiness=preflight_processing('exsitu',values,['project','images'])
        self.assertFalse(readiness['valid'])
        self.assertIn('EXPOSURE_WEIGHTS_REQUIRED',{row['code'] for row in readiness['issues']})
        self.assertEqual(snapshot(self.root),before)

if __name__=='__main__':unittest.main()
