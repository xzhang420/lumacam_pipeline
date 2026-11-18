"""Fresh Claude second-round counterexamples; tiny inputs and byte snapshots only."""
from contextlib import redirect_stdout
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd
import tifffile

from lumacam_pipeline.batch import run_batch
from lumacam_pipeline.cli import main
from lumacam_pipeline.config import load_config, save_config
from lumacam_pipeline.csv_export import comparison_table
from lumacam_pipeline.ec_contracts import convert_capacity, nearest_time_table, ECContractError
from lumacam_pipeline.paths import resolve_config_paths
from lumacam_pipeline.preflight import preflight_processing, preflight_visualization
from lumacam_pipeline.processing import create_processing_session
from lumacam_pipeline.visualization import open_visualization, load_visualization_settings, save_visualization_settings
from test_lumacam_pipeline import make_markerless_proposal


def policy(**extra):
    return {'capacity_semantics':'resetting_counter','file_boundary_policy':'restart',
        'file_boundary_overrides':{'sub/b.txt':'continuation'},'capacity_anchor':'zero_at_first',
        'capacity_to_thickness':1,'conversion_basis':'synthetic known conversion',
        'reset_policy':'declared_segments','reset_tolerance_mah':0,'zero_current_ma':1,
        'adding_current_sign':'negative','segments':[{'index':0,'event':'anchor','polarity':'adding'}],**extra}


def snapshot(root):
    return {str(path.relative_to(root))+('/' if path.is_dir() else ''):
            None if path.is_dir() else path.read_bytes() for path in root.rglob('*')}


class SecondConfigurationRepairTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name)
        self.images=self.root/'frames';self.images.mkdir()
        tifffile.imwrite(self.images/'one.tif',np.ones((3,3),np.float32),metadata=None,
            description='AcquisitionTime:2026-01-01T00:00:00Z')
        self.ec=self.root/'ec';(self.ec/'sub').mkdir(parents=True)
        for name,rows in [('a.txt',[(0,0),(1,1)]),('sub/b.txt',[(2,1.1),(3,1.2)])]:
            (self.ec/name).write_text('time/s\tEwe/V\t<I>/mA\tCapacity/mA.h\n'+
                ''.join(f'2026-01-01T00:00:0{second}Z\t0.1\t-5\t{value}\n' for second,value in rows))
        self.config={'reports':{'enabled':False},'electrochemistry':{
            'path':str(self.ec),'enabled':True,'report_summary':False,**policy()}}

    def test_fresh_ec_relative_override_and_portable_profile_copy(self):
        view=open_visualization(self.images,output_root=self.root/'profiles',config=self.config)
        before=snapshot(self.root)
        ready=preflight_visualization(self.images,output_root=self.root/'profiles',config=self.config,sections=['electrochemistry'])
        self.assertTrue(ready['valid'],ready['issues']);self.assertEqual(snapshot(self.root),before)
        result=view.run('electrochemistry')
        self.assertEqual(result.state.value,'completed',result.message)
        np.testing.assert_allclose(view.artifacts.require('echem_thickness'),[0,1,1.1,1.2])
        settings=save_visualization_settings(view)
        persisted=load_config(settings)[1]
        self.assertEqual(persisted['electrochemistry']['file_boundary_overrides'],{'sub/b.txt':'continuation'})
        copied=self.root/'copy with spaces Ω';copied.mkdir()
        for folder in ('frames','ec','profiles'):shutil.copytree(self.root/folder,copied/folder)
        shutil.rmtree(self.ec)
        reopened=load_visualization_settings(copied/'profiles/overview/settings.ini')
        result=reopened.run('electrochemistry')
        self.assertEqual(result.state.value,'completed',result.message)
        np.testing.assert_allclose(reopened.artifacts.require('echem_thickness'),[0,1,1.1,1.2])
        self.assertEqual(load_config(copied/'profiles/overview/settings.ini')[1]['electrochemistry']['file_boundary_overrides'],{'sub/b.txt':'continuation'})

    def test_resumed_api_and_cli_apply_relative_override_equally(self):
        profile=self.root/'resumed'
        view=open_visualization(self.images,output_root=profile,config={'reports':{'enabled':False}})
        save_visualization_settings(view)
        resumed=open_visualization(self.images,output_root=profile,config=self.config)
        result=resumed.run('electrochemistry')
        self.assertEqual(result.state.value,'completed',result.message)
        np.testing.assert_allclose(resumed.artifacts.require('echem_thickness'),[0,1,1.1,1.2])
        for fresh in (True,False):
            target=self.root/('cli-fresh' if fresh else 'resumed')
            arguments=['visualize','--input',str(self.images),'--output-root',str(target),'--sections','electrochemistry']
            for section,values in self.config.items():
                arguments += [argument for key,value in values.items() for argument in ('--set',f'{section}.{key}={json.dumps(value)}')]
            with redirect_stdout(io.StringIO()) as output:status=main(arguments)
            self.assertEqual(status,0,output.getvalue())
            reloaded=load_visualization_settings(target/'overview/settings.ini')
            result=reloaded.run('electrochemistry')
            self.assertEqual(result.state.value,'completed',result.message)
            np.testing.assert_allclose(reloaded.artifacts.require('echem_thickness'),[0,1,1.1,1.2])

    def test_unmatched_or_ambiguous_boundary_key_blocks_without_writes(self):
        for key in ('sub/typo.txt','/old/root/ec/sub/b.txt'):
            config=deepcopy(self.config);config['electrochemistry']['file_boundary_overrides']={key:'continuation'}
            before=snapshot(self.root)
            ready=preflight_visualization(self.images,output_root=self.root/'bad',config=config,sections=['electrochemistry'])
            self.assertFalse(ready['valid']);self.assertIn('FILE_BOUNDARY_SOURCE_UNMATCHED',{row['code'] for row in ready['issues']})
            view=open_visualization(self.images,output_root=self.root/'bad',config=config)
            result=view.run('electrochemistry')
            self.assertEqual(result.state.value,'failed');self.assertIn('FILE_BOUNDARY_SOURCE_UNMATCHED',result.message)
            self.assertEqual(snapshot(self.root),before)
        with self.assertRaisesRegex(ECContractError,'FILE_BOUNDARY_SOURCE_AMBIGUOUS'):
            convert_capacity([0,1,1.1],[-5]*3,source_ids=['/one/a.txt','/two/b.txt','/three/b.txt'],
                policy=policy(file_boundary_overrides={'b.txt':'continuation'}))
        with self.assertRaisesRegex(ECContractError,'FILE_BOUNDARY_SOURCE_CONFLICT'):
            convert_capacity([0,1],[-5]*2,source_ids=['/ec/a.txt','/ec/sub/b.txt'],
                policy=policy(file_boundary_overrides={'b.txt':'continuation','/ec/sub/b.txt':'restart'}))

    def test_conflicting_path_aliases_and_malformed_keys_never_silently_collapse(self):
        from lumacam_pipeline.paths import PathContractError
        for overrides in ({'sub/b.txt':'continuation',str(self.ec/'sub/b.txt'):'restart'},
                          {'./sub/b.txt':'continuation','sub/b.txt':'restart'}):
            config=deepcopy(self.config);config['electrochemistry']['file_boundary_overrides']=overrides
            before=snapshot(self.root)
            ready=preflight_visualization(self.images,config=config,sections=['electrochemistry'])
            self.assertFalse(ready['valid']);self.assertIn('FILE_BOUNDARY_SOURCE_CONFLICT',{row['code'] for row in ready['issues']})
            with self.assertRaisesRegex(PathContractError,'FILE_BOUNDARY_SOURCE_CONFLICT'):
                open_visualization(self.images,config=config)
            self.assertEqual(snapshot(self.root),before)
        for key in ('',123):
            config=deepcopy(self.config);config['electrochemistry']['file_boundary_overrides']={key:'restart'}
            with self.assertRaisesRegex(PathContractError,'FILE_BOUNDARY_INVALID'):
                open_visualization(self.images,config=config)

    def test_dotted_ec_root_and_explicit_root_file_identity_survive_save(self):
        dotted=self.root/'ec.counter Ω';self.ec.rename(dotted)
        config=deepcopy(self.config);config['electrochemistry']['path']=str(dotted)
        config['electrochemistry']['file_boundary_overrides'].update({str(dotted/'a.txt'):'restart'})
        view=open_visualization(self.images,output_root=self.root/'profiles',config=config)
        result=view.run('electrochemistry');self.assertEqual(result.state.value,'completed',result.message)
        np.testing.assert_allclose(view.artifacts.require('echem_thickness'),[0,1,1.1,1.2])
        settings=save_visualization_settings(view)
        self.assertEqual(load_config(settings)[1]['electrochemistry']['file_boundary_overrides'],
            {'sub/b.txt':'continuation','./a.txt':'restart'})

    def test_processing_save_relativizes_ec_keys_and_visualization_report_paths(self):
        config=self.root/'analysis/main.ini';config.parent.mkdir()
        values={'project':{'data_path':str(self.root)},'electrochemistry':{
            'path':str(self.ec),'file_boundary_overrides':{str(self.ec/'sub/b.txt'):'continuation'}}}
        save_config(config,'exsitu',values,portable=True)
        self.assertEqual(load_config(config)[1]['electrochemistry']['file_boundary_overrides'],{'sub/b.txt':'continuation'})
        view=open_visualization(self.images,output_root=self.root/'profiles',config={
            'reports':{'enabled':False,'combined_output':str(self.root/'combined'),
                       'combined_profiles_root':str(self.root/'profiles')}})
        settings=save_visualization_settings(view)
        saved=load_config(settings)[1]
        self.assertEqual(saved['reports']['combined_output'],'../../combined')
        self.assertEqual(saved['reports']['combined_profiles_root'],'..')
        resolved=resolve_config_paths(saved,settings,role='visualization')
        self.assertEqual(resolved['reports']['combined_output'],str(self.root/'combined'))

    def test_cli_saved_profile_relative_override_and_unmatched_key_have_same_contract(self):
        values=deepcopy(self.config)
        values['electrochemistry']['file_boundary_overrides']={}
        view=open_visualization(self.images,output_root=self.root/'profiles',config=values)
        settings=save_visualization_settings(view)
        with redirect_stdout(io.StringIO()) as output:
            status=main(['--config',str(settings),'visualize','--sections','electrochemistry',
                '--set','electrochemistry.file_boundary_overrides={"sub/b.txt":"continuation"}'])
        self.assertEqual(status,0,output.getvalue())
        reopened=load_visualization_settings(settings)
        self.assertEqual(reopened.run('electrochemistry').state.value,'completed')
        np.testing.assert_allclose(reopened.artifacts.require('echem_thickness'),[0,1,1.1,1.2])
        before=snapshot(self.root)
        with redirect_stdout(io.StringIO()) as output:
            status=main(['--config',str(settings),'visualize','--sections','electrochemistry',
                '--set','electrochemistry.file_boundary_overrides={"sub/typo.txt":"continuation"}'])
        self.assertEqual(status,1,output.getvalue())
        self.assertIn('FILE_BOUNDARY_SOURCE_UNMATCHED',output.getvalue())
        self.assertEqual(snapshot(self.root),before)

    def legacy(self):
        path=self.root/'legacy.ini'
        path.write_text('[pipeline]\npreset=exsitu\n[project]\ndata_path='+str(self.images)+'\n'
            '[corrections]\nenabled=false\n[background]\nenabled=false\n[reports]\nenabled=false\n')
        return path,load_config(path)[1]

    def test_legacy_direct_dispatch_and_batch_fail_before_any_write(self):
        path,legacy=self.legacy();before=snapshot(self.root)
        session=create_processing_session('exsitu',legacy)
        for action in ('project','images','background'):
            result=session.run(action)
            self.assertEqual(result.state.value,'failed');self.assertIn('MIGRATION_REQUIRED',result.message)
        self.assertEqual(snapshot(self.root),before)
        with self.assertRaisesRegex(ValueError,'MIGRATION_REQUIRED'):
            run_batch(self.images,['frames'],preset='exsitu',config=legacy,sections=['project','images'])
        self.assertEqual(snapshot(self.root),before)
        self.assertNotEqual(session.config.get('workflow',{}).get('scientific_policy'),'v3')
        saved=self.root/'saved-legacy.ini';save_config(saved,'exsitu',session.config)
        self.assertNotIn('scientific_policy = "v3"',saved.read_text())
        self.assertTrue(load_config(saved)[1].migration_required)

    def test_accidental_legacy_v3_marker_cannot_authorize_execution_or_survive_save(self):
        path,_=self.legacy()
        path.write_text(path.read_text()+'[workflow]\nscientific_policy=v3\nrole=processing\n')
        legacy=load_config(path)[1];before=snapshot(self.root)
        session=create_processing_session('exsitu',legacy)
        result=session.run('project')
        self.assertIn('MIGRATION_REQUIRED',result.message)
        self.assertEqual(snapshot(self.root),before)
        copy=self.root/'legacy-copy.ini';save_config(copy,'exsitu',legacy)
        self.assertTrue(load_config(copy)[1].migration_required)
        self.assertNotIn('scientific_policy',load_config(copy)[1].get('workflow',{}))

    def test_legacy_gui_discover_and_run_and_autosave_do_not_write(self):
        from lumacam_pipeline.gui import LumacamPipelineGUI
        path,_=self.legacy();gui=LumacamPipelineGUI('exsitu',workspace='processing')
        gui.config_path.value=str(path);gui._load_config(None)
        before=snapshot(self.root)
        for action in ('project','images'):
            with redirect_stdout(io.StringIO()) as output:gui._run(action)
            self.assertIn('MIGRATION_REQUIRED',output.getvalue())
            self.assertEqual(snapshot(self.root),before)
        with self.assertRaisesRegex(ValueError,'MIGRATION_REQUIRED'):gui._save_automatic_proposal_config()
        self.assertEqual(snapshot(self.root),before)
        self.assertNotEqual(gui.session.config.get('workflow',{}).get('scientific_policy'),'v3')

    def test_missing_project_prerequisite_agrees_with_execution_and_writes_nothing(self):
        config={'project':{'data_path':str(self.images),'variant':''},'corrections':{
            'enabled':True,'reference_enabled':False,'beam_enabled':False},'reports':{'enabled':False}}
        before=snapshot(self.root)
        ready=preflight_processing('exsitu',config,['corrections','images'])
        self.assertFalse(ready['valid']);self.assertIn('PREREQUISITE_REQUIRED',{row['code'] for row in ready['issues']})
        session=create_processing_session('exsitu',config)
        self.assertEqual(session.run('corrections').state.value,'waiting for input')
        self.assertEqual(session.run('images').state.value,'waiting for input')
        self.assertEqual(snapshot(self.root),before)
        with redirect_stdout(io.StringIO()) as output:
            status=main(['--data',str(self.images),'--preset','exsitu','process','--validate-only','--sections','corrections','images'])
        self.assertEqual(status,1,output.getvalue())
        self.assertEqual(snapshot(self.root),before)
        with redirect_stdout(io.StringIO()) as output:
            status=main(['--data',str(self.images),'--preset','exsitu','process','--sections','corrections','images'])
        self.assertEqual(status,1,output.getvalue())
        self.assertIn('PREREQUISITE_REQUIRED',output.getvalue())
        self.assertEqual(snapshot(self.root),before)

    def test_trusted_windows_ignore_naive_tiff_datetime_in_readiness_and_execution(self):
        proposal,layout,experiment,runs=make_markerless_proposal(self.root,values=(4,8))
        for run in runs:
            path=layout/'final'/experiment/'3to1000'/f'{run}_sumImage_3to1000.tiff'
            tifffile.imwrite(path,tifffile.imread(path),metadata=None,datetime='2026:08:20 12:00:00')
        config={'project':{'data_path':str(proposal),'experiment':experiment,'variant':'3to1000'},
            'corrections':{'enabled':True,'reference_enabled':False,'beam_enabled':False},
            'background':{'enabled':False},'reports':{'enabled':False}}
        for enabled in (True,False):
            config['corrections']['enabled']=enabled
            config['project']['analysis_name']='corrected' if enabled else 'original'
            actions=['project',*(['corrections'] if enabled else []),'images']
            before=snapshot(self.root)
            ready=preflight_processing('exsitu',config,actions)
            self.assertTrue(ready['valid'],ready['issues']);self.assertEqual(snapshot(self.root),before)
            session=create_processing_session('exsitu',config)
            for action in actions:
                result=session.run(action);self.assertEqual(result.state.value,'completed',result.message)
            self.assertEqual([value.isoformat() for value in session.artifacts.require('image_times')],
                ['2026-08-20T12:00:15+00:00','2026-08-20T12:01:15+00:00'])

    def test_rejected_match_keeps_nearest_offset_and_missing_ec_values(self):
        start=datetime(2026,1,1,tzinfo=timezone.utc)
        table=nearest_time_table([start+timedelta(hours=5),start-timedelta(seconds=5)],[1,2],
            [start,start+timedelta(hours=10)],{'potential':[.1,.2]},tolerance_seconds=30)
        self.assertEqual(list(table.match_status),['outside_tolerance','outside_ec_support'])
        self.assertTrue(table.echem_time.isna().all());self.assertTrue(table.potential.isna().all())
        self.assertTrue(table.time_offset_s.isna().all())
        self.assertEqual(list(table.nearest_time_offset_s),[18000,-5])
        self.assertTrue(table.nearest_echem_time.notna().all())

    def test_csv_and_synchronization_share_gap_status_offsets_and_duplicate_rejection(self):
        start=datetime(2026,1,1,tzinfo=timezone.utc)
        image_times=[start-timedelta(seconds=5),start+timedelta(seconds=5),start+timedelta(hours=5)]
        ec_times=[start,start+timedelta(hours=10)]
        images=pd.DataFrame({'frame':[0,1,2],'image_time_utc':pd.to_datetime(image_times),'image_mean_value':[1,2,3]})
        ec=pd.DataFrame({'echem_time_utc':pd.to_datetime(ec_times),'elapsed_h':[0,10],'potential_V':[.1,.2]})
        csv=comparison_table(images,ec)
        sync=nearest_time_table(image_times,[1,2,3],ec_times,{'potential_V':[.1,.2]})
        self.assertEqual(list(csv.match_status),list(sync.match_status))
        np.testing.assert_allclose(csv.time_offset_s,sync.time_offset_s,equal_nan=True)
        np.testing.assert_allclose(csv.nearest_time_offset_s,sync.nearest_time_offset_s)
        np.testing.assert_allclose(csv.potential_V,sync.potential_V,equal_nan=True)
        self.assertEqual(csv.matched.tolist(),[False,True,False])
        conflict=pd.concat([ec,ec.iloc[[0]].assign(potential_V=99)],ignore_index=True)
        with self.assertRaisesRegex(ECContractError,'EC_DUPLICATE_CONFLICT'):
            comparison_table(images,conflict)
        with self.assertRaisesRegex(ECContractError,'EC_DUPLICATE_CONFLICT'):
            nearest_time_table(image_times,[1,2,3],list(conflict.echem_time_utc),{'potential_V':list(conflict.potential_V)})
        repeated=pd.concat([ec.assign(source_file='a.txt'),ec.iloc[[0]].assign(source_file='b.txt')],ignore_index=True)
        same=comparison_table(images,repeated)
        self.assertEqual(same.match_status.tolist(),csv.match_status.tolist())
        np.testing.assert_allclose(same.potential_V,csv.potential_V,equal_nan=True)
