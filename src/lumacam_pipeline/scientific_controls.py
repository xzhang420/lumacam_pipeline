"""Shared human controls for explicit scientific decisions and safe migration."""
from __future__ import annotations

from copy import deepcopy
from html import escape
import json
from pathlib import Path


QUANTITIES=[('Unknown / not declared','unknown'),('Reconstructed counts','reconstructed_counts'),
            ('Normalized count-like signal','normalized_counts'),('Reference ratio','reference_ratio'),
            ('Calibrated thickness (µm)','calibrated_thickness'),('Generic signal','generic_signal')]


class ScientificControls:
    """Changed controls only; existing valid decisions and output styles survive."""
    def __init__(self,w,*,role,get_session,get_config_path,reload_config,preflight,get_save_destination=None):
        self.w=w;self.role=role;self.get_session=get_session;self.get_config_path=get_config_path
        self.get_save_destination=get_save_destination or get_config_path
        self.reload_config=reload_config;self.preflight_callback=preflight;self.fields={};self.parsers={};self.snapshot={};self.unit_fields={};self._loading_units=False;self._segment_values=[];self._relocation_review=None
        self.status=w.HTML();self.provenance=w.HTML();self.migration_status=w.HTML()
        groups=[]
        if role=='processing':
            groups.append(('Timing and beam support',[
                self.text('timing.acquisition_timezone','Acquisition timezone for naive timestamps','Examples: UTC, Europe/Zurich. Required only when source timestamps lack an explicit UTC offset.'),
                self.text('timing.beam_timezone','Beam-history timezone for naive timestamps','The beam clock is a separate source. Do not assume it uses the acquisition timezone.'),
                self.choice('timing.beam_gap_policy','Beam sampling gap policy',[('Strict supported intervals','strict'),('Hold small gaps; mark disruptions','bounded_hold'),('Explicit legacy hold','legacy_hold')],'Bounded hold uses the last preceding value for small gaps; larger or cumulative gaps create invalid black placeholders. Strict and legacy behavior remain available.'),
                self.number('timing.beam_max_interval_seconds','Maximum supported beam interval (seconds)','Declare justified interval support. Cadence does not establish whether beam values are compatible rates or counts per bin; no unit rescaling is inferred.'),
                self.number('timing.beam_gap_hold_seconds','Gap hold limit per image (seconds; explicit, e.g. 11)','Bounded hold only: maximum full gap and combined gap overlap in an image. Above either limit, exclude the image and mark beam disruption. Every held/dropped exposure is audited.'),
                self.text('timing.count_window_attestation','Legacy TIFF / count-window identity attestation','Use only when reduction history confirms that the exact included/excluded records produced this TIFF generation. This is not boilerplate to bypass a warning; without evidence, leave it blocked and choose work not requiring the correction.',multiline=True)]))
            groups.append(('Quantities and publication',[
                self.choice('corrections.reference_enabled','Reference correction', [('Use the selected reference input',None),('Enabled',True),('Disabled',False)],'A selected reference is an explicit input decision. Preserve a disabled operation even when an old path remains.'),
                self.choice('corrections.beam_enabled','Beam intensity correction', [('Use the selected beam-history input',None),('Enabled',True),('Disabled',False)],'A missing enabled beam history blocks; a retained inactive path does not enable correction.'),
                self.choice('corrections.enabled','Run the correction stage',[('Enabled',True),('Disabled',False)],'Disable for already processed images. Analysis does not rerun corrections.'),
                self.choice('corrections.quantity_kind','Quantity after reference correction',QUANTITIES,'A reference ratio becomes calibrated thickness only with an explicit calibration declaration.'),
                self.number('corrections.nominal_exposure_seconds','Nominal exposure target (seconds)','Applicable sample, reference and background targets must be compatible. Use trusted metadata or an explicit declaration; do not infer a rescaling.'),
                self.number('corrections.reference_thickness_um','Known reference thickness (µm)','Required only for calibrated-thickness output. A mode name does not establish calibration.'),
                self.choice('images.quantity_kind','Input quantity when corrections are disabled',QUANTITIES,'Choose only from trusted input metadata or an explicit scientific declaration.'),
                self.choice('images.merge_timestamp_policy','Merged timestamp when exposure windows are missing',[('Keep image index (no invented clock)','index'),('Explicit exposure centroid','exposure_centroid'),('Explicit legacy middle frame','legacy_middle')],'An exposure centroid requires real exposure windows or explicit positive weights plus trusted timestamps.'),
                self.text('corrections.normalization_compatibility','Declared normalization compatibility (if applicable)','Only declare a common existing normalization basis when supported by metadata; this does not rescale mismatched legacy exposures.'),
                self.check('corrections.allow_partial','Allow incomplete correction-source publication','Permission is explicit for this stage; exact failed sources and incomplete status remain recorded.'),
                self.check('background.allow_partial','Allow incomplete background-source publication','Permission is explicit for the selected background stage.'),
                self.check('images.allow_partial','Allow explicitly incomplete image publication','Enables partial source publication for the selected processing stages. Excluded identities and incomplete status remain recorded.'),
                self.w.HTML('<small>Processing retains imputed masks. Choose metric inclusion in the visualization workspace.</small>')]))
            advanced=[self.json_field('images.exposure_weights','Exposure weights (seconds, JSON array)','Only when newly merging imported images without full exposure windows.'),
                      self.json_field('images.timestamp_folds','Acquisition DST fold overrides (JSON index → 0/1)','Required for ambiguous repeated local timestamps; no fold is inferred from order.'),
                      self.json_field('timing.beam_folds','Beam DST fold overrides (JSON index → 0/1)','Separate source clock; explicit offsets are preferable.'),
                      self.json_field('corrections.prepared_reference_metadata','Legacy prepared reference declaration (JSON)','Only for prepared references lacking a verified normalization sidecar.'),
                      self.json_field('background.prepared_metadata','Legacy prepared background declaration (JSON)','Declare quantity and matching normalization basis; do not invent a calibration.')]
        else:
            groups.append(('Input and metric decisions',[
                self.choice('input.quantity_kind','Declared input quantity',QUANTITIES,'Trusted manifest metadata takes precedence. A filename or NCI mode is not a physical quantity.'),
                self.choice('image_measurements.ob_support_policy','OB reference coverage for mean thickness',
                            [('Measured coverage','measured'),('Include exploratory rim','include_exploratory')],
                            'Shows which part of the sample has a measured reference. An accepted extrapolated rim is a separate exploratory estimate.'),
                self.check('image_measurements.include_imputed','Include finite imputed pixels in metrics','Finite replacements remain flagged; invalid pixels are never filled automatically.'),
                self.choice('image_measurements.zero_policy','Genuine zero-image policy',[('Valid zero with warning','valid'),('Explicit legacy zero invalid','legacy_zero_invalid')],'New results retain genuine zeros. Compatibility exclusions must stay explicit.'),
                self.number('synchronization.tolerance_seconds','Nearest-time match tolerance (seconds)','Finite positive tolerance; unmatched or out-of-range observations remain missing.')]))
            groups.append(('Quantitative electrochemistry (optional)',[
                self.check('electrochemistry.thickness_requested','Request quantitative EC thickness','Leave off for potential/current-only analysis. Quantitative thickness requires all applicable declarations below.'),
                self.choice('electrochemistry.capacity_semantics','Capacity-counter meaning',[('No quantitative thickness','disabled'),('Resetting capacity counter','resetting_counter'),('Signed cumulative counter','signed_cumulative')],'Do not infer the counter meaning from a filename, potential sign or a decrease.'),
                self.choice('electrochemistry.file_boundary_policy','Default behavior at EC file boundaries',[('Not declared',''),('Counter continues','continuation'),('Counter restarts','restart')],'Existing decisions apply unless explicitly overridden for a source file.'),
                self.choice('electrochemistry.reset_policy','Counter reset policy',[('Not declared',''),('Explicit declared segment boundaries','declared_segments'),('Explicit legacy restart on decrease','legacy_restart_on_decrease')],'Declared boundaries preserve full-record indexing; a zoom never changes the integration anchor.'),
                self.number('electrochemistry.reset_tolerance_mah','Counter reset tolerance (mAh)','Nonnegative tolerance, explicitly supplied for the selected counter policy.'),
                self.choice('electrochemistry.capacity_anchor','Capacity anchor',[('Not declared',''),('Zero at first observation','zero_at_first'),('Include initial counter value','include_initial')],'Include-initial also requires a declared earlier counter origin.'),
                self.choice('electrochemistry.adding_current_sign','Current polarity that adds capacity',[('Not declared',''),('Negative current adds','negative'),('Positive current adds','positive')],'Confirm electrode/current convention. The application does not infer plating polarity.'),
                self.number('electrochemistry.zero_current_ma','Current deadband (mA)','Explicit nonnegative threshold defining rest. Rest holds accumulated capacity; active current must agree with the declared segment polarity.'),
                self.number('electrochemistry.capacity_to_thickness','Capacity-to-thickness factor (µm/mAh)','Positive finite factor with an independently justified conversion basis.'),
                self.text('electrochemistry.conversion_basis','Capacity-to-thickness conversion basis','State the scientific basis, area/material constants or calibration for this conversion.'),
                self.text('electrochemistry.earlier_origin','Earlier counter origin (if include initial)','Required when the first observed counter already includes earlier transferred charge.'),
                self.text('electrochemistry.time_origin','Origin of relative EC time (ISO date/time)','Required when EC time is seconds rather than an absolute clock. Include a UTC offset.'),
                self.segments(),self.unit_mapping_controls()]))
            advanced=[self.json_field('input.timestamp_folds','Image DST fold overrides (JSON index → 0/1)','Only ambiguous naive timestamps require folds; use the input timezone control above.'),
                      self.json_field('electrochemistry.timestamp_folds','EC DST fold overrides (JSON index → 0/1)','Repeated local clock times need explicit fold declarations.'),
                      self.json_field('electrochemistry.file_boundary_overrides','Per-source EC boundary overrides (JSON)','Map an explicit source path or basename to continuation/restart.'),
                      self.json_field('electrochemistry.unit_mapping','EC unit declarations (JSON)','For unknown headers only: current, capacity and potential units. Recognized headers are converted numerically.')]
        accord=w.Accordion(children=[w.VBox(items) for _,items in groups],selected_index=None,layout=w.Layout(width='100%'))
        for index,(title,_) in enumerate(groups):accord.set_title(index,title)
        advanced_box=w.Accordion(children=[w.VBox(advanced)],selected_index=None);advanced_box.set_title(0,'Advanced scientific overrides')
        action_labels={'project':'Project and input selection','corrections':'Reference and beam corrections','background':'Background correction',
            'images':'Load and publish processed images','average':'Average image','quality':'Image quality',
            'image_measurements':'ROI / thickness measurements','electrochemistry':'Load electrochemistry','synchronization':'Nearest-time synchronization',
            'selection':'Select image frames','inhomogeneity':'Spatial inhomogeneity','image_plot':'Image panel',
            'csv_export':'CSV tables','tof_cube':'Reconstructed time-of-flight cube','image_video':'Image movie','combined_plot':'Electrochemistry / image curve'}
        actions=['project','corrections','background','images','average'] if role=='processing' else ['quality','image_measurements','electrochemistry','synchronization','selection','inhomogeneity','image_plot','csv_export','tof_cube','image_video','combined_plot']
        self.actions=w.SelectMultiple(options=[(action_labels[action],action) for action in actions],value=('project','corrections','images','average') if role=='processing' else ('selection','image_plot'),description='Validate actions',rows=5,style={'description_width':'initial'},layout=w.Layout(width='100%'))
        self.copy_path=w.Text(description='Migrated copy path',style={'description_width':'initial'},layout=w.Layout(width='100%'))
        self.migration_capacity_choice=w.Dropdown(options=[('Not reviewed',None),('Potential/current only; no quantitative thickness','disabled'),
            ('Declare resetting capacity counter','resetting_counter'),('Declare signed cumulative capacity','signed_cumulative')],
            value=None,description='Legacy EC thickness decision',style={'description_width':'initial'},layout=w.Layout(width='100%',display='none'))
        migration=w.VBox([self.button('Preview legacy migration (read-only)',self.preview_migration),self.migration_capacity_choice,self.copy_path,
                         self.button('Save migrated copy',lambda:self.save_migration(copy=True)),
                         self.button('Replace legacy INI with verified backup',lambda:self.save_migration(copy=False)),self.migration_status])
        migration_fold=w.Accordion(children=[migration],selected_index=None);migration_fold.set_title(0,'Legacy configuration migration')
        self.widget=w.VBox([w.HTML('<b>Scientific decisions and readiness</b><br><small>Blank required declarations block only their applicable actions. Existing decisions are retained. <a href="docs/glossary.md" target="_blank">Glossary and scientific limits</a>.</small>'),
            accord,advanced_box,self.button('Apply decisions to session (no files)',self.apply_current),self.actions,
            self.button('Validate selected actions (read-only)',self.validate),self.status,self.provenance,migration_fold,self.relocation_controls()])
        self.populate()

    def unit_mapping_controls(self):
        choices={'current':[('Use explicit header unit',''),('Amperes (A)','A'),('Milliamperes (mA)','mA'),('Microamperes (µA)','uA')],
            'capacity':[('Use explicit header unit',''),('Ampere hours (Ah)','Ah'),('Milliampere hours (mAh)','mAh'),('Coulombs (C)','C')],
            'potential':[('Use explicit header unit',''),('Volts (V)','V'),('Millivolts (mV)','mV')]}
        rows=[self.w.HTML('<b>Unit mapping for ambiguous EC headers</b><br><small>Keep header units when explicit. A mapping is a scientific declaration; recognized units are converted numerically before calculations.</small>')]
        for role,options in choices.items():
            control=self.w.Dropdown(options=options,description=role.capitalize()+' unit',style={'description_width':'initial'},layout=self.w.Layout(width='100%'))
            self.unit_fields[role]=control
            def changed(change,role=role):
                if self._loading_units or change['name']!='value':return
                try:
                    mapping=json.loads(self.fields['electrochemistry.unit_mapping'].value or '{}')
                    if not isinstance(mapping,dict):raise ValueError('EC unit mapping must be a JSON object.')
                    if change['new']:mapping[role]=change['new']
                    else:mapping.pop(role,None)
                    self.fields['electrochemistry.unit_mapping'].value=json.dumps(mapping,ensure_ascii=False)
                except (ValueError,TypeError) as exc:self.status.value='<b>Blocked:</b> '+escape(str(exc))
            control.observe(changed,names='value');rows.append(control)
        return self.w.VBox(rows)

    def populate_unit_choices(self,mapping):
        self._loading_units=True
        try:
            for role,control in self.unit_fields.items():
                value=mapping.get(role,'');options=list(control.options)
                if value not in [item[1] for item in options]:control.options=options+[(str(value),value)]
                control.value=value
        finally:self._loading_units=False

    def relocation_controls(self):
        self.relocation_mapping=self.w.Textarea(value='{}',description='Reviewed path mapping (JSON)',style={'description_width':'initial'},layout=self.w.Layout(width='100%',height='75px'))
        self.relocation_mode=self.w.Dropdown(options=[('Save a new relocated copy','copy'),('Replace selected INI with backup','replace')],value='copy',description='Save mode',style={'description_width':'initial'},layout=self.w.Layout(width='100%'))
        self.relocation_path=self.w.Text(description='Relocated copy path',style={'description_width':'initial'},layout=self.w.Layout(width='100%'))
        self.relocation_status=self.w.HTML()
        content=self.w.VBox([self.w.HTML('Foreign paths require an explicit old-prefix to new-prefix mapping. Preview resolves paths; it never moves or renames data.'),
            self.relocation_mapping,self.relocation_mode,self.relocation_path,
            self.button('Preview relocation (read-only)',self.preview_relocation),
            self.button('Save reviewed relocation',self.save_relocation),self.relocation_status])
        fold=self.w.Accordion(children=[content],selected_index=None);fold.set_title(0,'Move or copy a configuration between computers')
        return fold

    def _relocation_inputs(self):
        from .handover import file_digest
        source=self.get_config_path()
        if not source or not Path(source).is_file():raise ValueError('Choose the existing INI in the configuration field first.')
        source=Path(source).expanduser().resolve()
        mapping=json.loads(self.relocation_mapping.value or '{}')
        if not isinstance(mapping,dict):raise ValueError('Path mapping must be a JSON object of old prefixes to new prefixes.')
        if self.relocation_mode.value=='copy':
            if not self.relocation_path.value.strip():raise ValueError('Choose a new relocated-copy INI path before previewing.')
            target=Path(self.relocation_path.value).expanduser().resolve()
            if target.exists():raise FileExistsError(f'CONFIG_EXISTS: {target}; choose a new copy path or explicitly select replacement with backup.')
        else:target=source
        signature=(str(source),file_digest(source),json.dumps(mapping,sort_keys=True),self.relocation_mode.value,str(target))
        return source,target,mapping,signature

    def preview_relocation(self):
        from .config import load_config
        from .paths import relocation_preview
        source,target,mapping,signature=self._relocation_inputs()
        _,values=load_config(source)
        report=relocation_preview(values,mapping,config_path=source,role=self.role)
        self._relocation_review=(signature,report)
        self.relocation_status.value='<b>'+('Ready for explicit save' if report['valid'] else 'Blocked')+'</b><p>Planned save: <code>'+escape(str(target))+'</code>. No data moves.</p><details open><summary>Resolved paths and issues</summary><pre>'+escape(json.dumps(report,default=str,indent=2))+'</pre></details>'
        return report

    def save_relocation(self):
        from .config import load_config,save_config
        source,target,_,signature=self._relocation_inputs()
        if not self._relocation_review or self._relocation_review[0]!=signature:
            raise ValueError('Preview the current mapping, source and save destination before saving relocation.')
        report=self._relocation_review[1]
        if not report['valid']:raise ValueError('RELOCATION_BLOCKED: resolve the preview issues before saving.')
        preset,_=load_config(source)
        values=report['resolved_config'] if target.parent!=source.parent else report['config']
        if hasattr(values,'origins'):
            for change in report['changes']:values.origins[change['setting']]='gui_relocation_decision'
        save_config(target,preset,values,backup=True,portable=self.role=='processing')
        self.reload_config(target);self._relocation_review=None
        self.relocation_status.value='Saved reviewed relocation: <code>'+escape(str(target))+'</code>. Source data unchanged.'
        return target

    def help(self,text):return self.w.HTML('<details><summary>Why / meaning ⓘ</summary>'+escape(text)+'</details>')
    def field(self,name,label,control,parser,help_text):
        self.fields[name]=control;self.parsers[name]=parser
        return self.w.VBox([self.w.HTML('<span>'+escape(label)+'</span>'),control,self.help(help_text)])
    def text(self,name,label,help_text,multiline=False):
        control=self.w.Textarea(layout=self.w.Layout(width='100%',height='70px')) if multiline else self.w.Text(layout=self.w.Layout(width='100%'))
        return self.field(name,label,control,lambda x:x.strip(),help_text)
    def number(self,name,label,help_text):return self.field(name,label,self.w.Text(layout=self.w.Layout(width='100%')),lambda x:float(x) if x.strip() else None,help_text)
    def check(self,name,label,help_text):return self.field(name,label,self.w.Checkbox(indent=False),bool,help_text)
    def choice(self,name,label,options,help_text):return self.field(name,label,self.w.Dropdown(options=options,layout=self.w.Layout(width='100%')),lambda x:x,help_text)
    def json_field(self,name,label,help_text):return self.field(name,label,self.w.Textarea(layout=self.w.Layout(width='100%',height='65px')),lambda x:json.loads(x or '{}'),help_text)
    def segments(self):
        def parse(text):
            rows=[]
            for line in text.splitlines():
                if not line.strip():continue
                parts=[part.strip() for part in line.split(',')]
                if len(parts)!=3:raise ValueError('Counter segments use one line per boundary: index,event,polarity (for example 0,anchor,adding).')
                index=int(parts[0]);row=deepcopy(next((item for item in self._segment_values if item.get('index')==index),{}))
                row.update(index=index,event=parts[1])
                if parts[2]:row['polarity']=parts[2]
                else:row.pop('polarity',None)
                rows.append(row)
            return rows
        return self.field('electrochemistry.segments','Declared counter segments: index,event,polarity',self.w.Textarea(layout=self.w.Layout(width='100%',height='85px')),parse,
            'One boundary per line, for example 0,anchor,adding then 120,restart,removing. Indices are in the full sorted EC record. Advanced existing segment details survive while this control is untouched.')
    def button(self,label,callback):
        button=self.w.Button(description=label,layout=self.w.Layout(width='auto',min_width='290px'))
        def safe(_):
            try:callback()
            except Exception as exc:self.status.value='<b>Blocked:</b> '+escape(str(exc))
        button.on_click(safe);return button

    def populate(self,values=None):
        session=self.get_session();values=values if values is not None else session.config if session else {}
        for name,control in self.fields.items():
            section,key=name.split('.',1);value=values.get(section,{}).get(key)
            if name=='electrochemistry.segments':
                self._segment_values=deepcopy(value or [])
                control.value='\n'.join(f"{row.get('index',0)},{row.get('event','anchor')},{row.get('polarity','')}" for row in value or [])
            elif isinstance(control,self.w.Checkbox):control.value=bool(value) if value is not None else key=='include_imputed'
            elif isinstance(control,self.w.Dropdown):
                options=list(control.options);allowed=[item[1] if isinstance(item,tuple) else item for item in options]
                if value is not None and value not in allowed:control.options=options+[(str(value),value)]
                if value is not None:control.value=value
                elif None in allowed:control.value=None
                elif '' in allowed:control.value=''
                elif key=='quantity_kind':control.value='unknown'
            elif isinstance(value,(dict,list,tuple)):control.value=json.dumps(value,ensure_ascii=False)
            elif value is None:control.value='[]' if name=='images.exposure_weights' else '{}' if 'folds' in key or key in {'prepared_metadata','prepared_reference_metadata','unit_mapping','file_boundary_overrides'} else ''
            else:control.value=str(value)
        if self.role=='processing' and values.get('corrections',{}).get('quantity_kind') != 'calibrated_thickness':
            origin=getattr(values,'origins',{}).get('corrections.reference_thickness_um','')
            if not origin or origin.startswith(('builtin_','legacy_api_','approved_')):
                self.fields['corrections.reference_thickness_um'].value=''
        if self.unit_fields:self.populate_unit_choices(values.get('electrochemistry',{}).get('unit_mapping') or {})
        self.snapshot={name:deepcopy(control.value) for name,control in self.fields.items()}
        self.refresh_provenance(values)

    def updates(self,*,all_fields=False):
        updates={}
        for name,control in self.fields.items():
            if not all_fields and self.snapshot.get(name)==control.value:continue
            section,key=name.split('.',1);value=self.parsers[name](control.value)
            updates.setdefault(section,{})[key]=value
        if updates.get('corrections',{}).get('quantity_kind')=='calibrated_thickness' and not self.fields['corrections.reference_thickness_um'].value.strip():
            updates['corrections']['reference_thickness_um']=None
        if self.role=='visualization':
            for key in ('include_imputed','zero_policy'):
                if key in updates.get('image_measurements',{}):updates.setdefault('inhomogeneity',{})[key]=updates['image_measurements'][key]
        from .catalog import require_valid_config
        require_valid_config(updates)
        return updates

    def input_values(self):
        return {name.split('.',1)[1]:self.parsers[name](control.value) for name,control in self.fields.items() if name.startswith('input.')}

    def apply(self,session):
        updates=self.updates()
        combined=deepcopy(session.config)
        for section,options in updates.items():combined.setdefault(section,{}).update(options)
        from .catalog import require_valid_config
        require_valid_config(combined)
        for section,options in updates.items():
            if section in session.sections:session.configure(section,**options)
            else:session.config.setdefault(section,{}).update(options)
            if hasattr(session.config,'origins'):
                for key in options:session.config.origins[f'{section}.{key}']='gui_decision'
        if 'timing' in updates:
            for section in ('corrections','background','images'):
                if section not in session.sections:continue
                session.outcomes.pop(section,None);session.artifacts.discard_by_producer(section)
                session._invalidate_consumers(session.sections[section].produces)
        self.snapshot={name:deepcopy(control.value) for name,control in self.fields.items()}
        self.refresh_provenance(session.config)
        return updates

    def apply_current(self):
        session=self.get_session()
        if session is None:raise ValueError('Open or load the dataset/profile first; decisions can be supplied before opening through the controls.')
        if self.role=='visualization' and 'input' in self.updates():raise ValueError('Input decoding decisions changed. Click Open images to reload with them before saving or running.')
        self.apply(session);self.status.value='Decisions applied in memory. Use Save to persist them before an action.'

    def refresh_provenance(self,values=None):
        session=self.get_session();values=values if values is not None else session.config if session else {}
        path=self.get_save_destination() or '(choose a config/profile destination)'
        origins=getattr(values,'origins',{})
        rows=''.join('<tr><td>'+escape(name)+'</td><td>'+escape(str(origins.get(name,'not yet declared')) )+'</td></tr>' for name in self.fields)
        self.provenance.value='<p><b>Settings save destination:</b> <code>'+escape(str(path))+'</code></p><details><summary>Decision origins</summary><table>'+rows+'</table></details>'

    def validate(self):
        report=self.preflight_callback(list(self.actions.value))
        issues=report.get('issues',[])
        self.status.value='<b>'+('Ready' if report.get('valid') else 'Blocked')+'</b> — read-only validation'+('<ul>'+''.join('<li><code>'+escape(row['code'])+'</code>: '+escape(row.get('question') or row['message'])+'</li>' for row in issues)+'</ul>' if issues else '')
        self.status.value+='<details><summary>Effective settings, origins and planned paths</summary><pre>'+escape(json.dumps(report,default=str,indent=2))+'</pre></details>'
        self.refresh_provenance()
        return report

    def preview_migration(self):
        from .config import migration_preview
        source=self.get_config_path()
        if not source:raise ValueError('Choose the existing legacy INI in the main configuration field first.')
        preview=migration_preview(source)
        self._migration_capacity_required=any(row['code']=='CAPACITY_SEMANTICS_REQUIRED' for row in preview['issues'])
        self.migration_capacity_choice.layout.display='' if self._migration_capacity_required else 'none'
        self.migration_capacity_choice.value=None
        from .config import ConfigValues
        self.populate(ConfigValues(preview['effective_settings'],origins=preview['origins']))
        self.copy_path.value=str(Path(source).with_name(Path(source).stem+'_v3.ini'))
        self.migration_status.value='<b>'+('Migration required' if preview['migration_required'] else 'Already versioned')+'</b><pre>'+escape(json.dumps(preview,default=str,indent=2))+'</pre>'
        return preview

    def save_migration(self,*,copy):
        from .config import migrate_config
        source=self.get_config_path()
        if not source:raise ValueError('Choose the legacy INI first.')
        destination=self.copy_path.value.strip() if copy else None
        decisions=self.updates()
        if getattr(self,'_migration_capacity_required',False):
            choice=self.migration_capacity_choice.value
            if choice is not None:
                decisions.setdefault('electrochemistry',{}).update(capacity_semantics=choice,thickness_requested=choice!='disabled')
            elif 'capacity_semantics' not in decisions.get('electrochemistry',{}):
                raise ValueError('CAPACITY_SEMANTICS_REQUIRED: review the legacy EC thickness decision; choose potential/current only, or supply the quantitative declarations.')
        values=migrate_config(source,decisions=decisions,output=destination)
        target=destination or source
        self.reload_config(target)
        self.populate(values)
        self.migration_status.value='Saved migrated '+('copy' if copy else 'INI with verified backup')+': <code>'+escape(str(target))+'</code>'
        return target
