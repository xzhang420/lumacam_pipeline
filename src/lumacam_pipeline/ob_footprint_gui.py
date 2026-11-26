"""Notebook editor and native-coordinate preview for an optional OB footprint recipe."""
from __future__ import annotations

import json
from copy import deepcopy
from html import escape
from pathlib import Path

import numpy as np


def geometry_preview(recipe, base, reference_image=None):
    """Render only declared geometry. Passing the geometric check does not qualify a rim."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    from .ob_footprint_recipe import parse_recipe, radial_grid
    geometry = parse_recipe(recipe, base)
    shape = geometry.grid_shape
    mask = geometry.target
    if not mask.any():
        raise ValueError("The target is empty on the declared grid.")
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    try:
        if reference_image is not None:
            arr = np.asarray(reference_image)
            if arr.shape != shape:
                raise ValueError(f"Selected image shape {arr.shape} differs from the declared grid {shape}.")
            ax.imshow(arr, cmap='gray', interpolation='nearest', origin='upper')
        else:
            ax.imshow(np.zeros(shape, dtype=np.uint8), cmap='Greys', vmin=0, vmax=1, origin='upper')
        union = np.zeros(shape, bool)
        for i, pos in enumerate((geometry.primary, *geometry.additional)):
            c = pos.circle
            valid = radial_grid(shape, c) <= pos.trusted_radius
            if pos.valid_mask is not None:
                valid &= pos.valid_mask
            union |= valid
            colour = 'tab:blue' if i == 0 else 'tab:green'
            ax.add_patch(Circle((c.x, c.y), c.radius, fill=False, color=colour,
                                linestyle=':', label=f"Foil {i+1} outer edge"))
            ax.add_patch(Circle((c.x, c.y), pos.trusted_radius, fill=False,
                                color=colour, label=f"Foil {i+1} guarded interior"))
        allowed = ~geometry.exclusions & (geometry.segments > 0)
        from matplotlib.colors import ListedColormap
        area = np.ma.masked_where(~(mask & allowed & union), np.ones(shape, np.uint8))
        ax.imshow(area, cmap=ListedColormap(['#58b4ac']), alpha=.28, interpolation='nearest')
        if geometry.target_circle:
            c = geometry.target_circle
            ax.add_patch(Circle((c.x, c.y), c.radius, fill=False, color='tab:red', label='Sample target'))
        elif mask.any() and not mask.all():
            ax.contour(mask, levels=[.5], colors=['tab:red'], linewidths=1)
        ax.set(title='Declared coverage before signal and overlap checks', xlabel='Detector column (px)', ylabel='Detector row (px)')
        ax.legend(fontsize=8, loc='best')
        return fig, int((mask & allowed & union).sum()), int(mask.sum())
    except Exception:
        plt.close(fig)
        raise


class FootprintEditor:
    """Save a named recipe explicitly. Loading a config never rewrites its recipe."""

    def __init__(self, gui):
        self.gui = gui
        w = gui.w
        self.recipe_path = gui._text('OB coverage recipe (.json)')
        browse = gui._button('Browse')
        browse.on_click(lambda _: gui._browse_path(self.recipe_path, mode='file', title='Select an OB coverage recipe', extensions=('.json',)))
        self.mode = w.Dropdown(options=[('Measured footprint', 'measured'), ('Shifted reference positions', 'union'),
                                       ('Exploratory rim', 'rim')], description='Coverage')
        self.rows = gui._int('Detector rows', 0)
        self.columns = gui._int('Detector columns', 0)
        self.foil = [gui._float('Foil '+name, 0) for name in ('x', 'y', 'radius (px)')]
        self.target = [gui._float('Sample '+name, 0) for name in ('x', 'y', 'radius (px)')]
        self.guard = gui._float('Inward edge guard (px)', 0)
        self.filter_radius = gui._float('Upstream filter radius (px)', 0)
        self.acquisition = gui._text('Primary acquisition ID')
        self.registration = gui._text('Detector registration evidence')
        self.edge = gui._text('Edge guard evidence')
        self.mask = gui._text('Target mask instead of circle (optional)')
        self.excluded = gui._text('Excluded pixels mask (optional)')
        self.extra = w.Textarea(value='{}',description='Additional settings',layout=w.Layout(width='97%',height='150px'),style={'description_width':'initial'})
        self.overlay = gui._text('Reference TIFF for overlay (optional)')
        img_browse = gui._button('Browse')
        img_browse.on_click(lambda _: gui._browse_path(self.overlay,mode='file',title='Choose a native reference image for the geometry preview',extensions=('.tif','.tiff')))
        load, preview, save = [gui._button(t) for t in ('Load recipe into editor','Preview geometry','Save recipe')]
        self.status = w.HTML()
        self.output = w.Output()
        self.loaded = None
        self.original = None
        for btn, fn in ((load,self.load),(preview,self.preview),(save,self.save)):
            btn.on_click(self._callback(fn))
        inner = [w.HTML('<p>A blank recipe path disables partial-reference handling. Select an existing recipe or enter a new JSON filename. '
                        'Coordinates use native pixels, x = column and y = row. Save your edited recipe before processing.</p>'),
                 gui._path_row(self.recipe_path,browse),load,self.mode,gui._row([self.rows,self.columns]),
                 gui._row(self.foil),gui._row(self.target),gui._row([self.guard,self.filter_radius]),self.mask,self.excluded,self.acquisition,self.registration,self.edge,
                 w.HTML('<small>Additional settings hold evidence, additional physical positions, or rim tolerances. See the OB coverage guide in docs.</small>'),
                 self.extra,gui._path_row(self.overlay,img_browse),gui._row([preview,save]),self.status,self.output]
        self.widget = w.Accordion(children=[gui._section(inner)],selected_index=None)
        self.widget.set_title(0, 'Partial OB coverage (optional)')

    def _callback(self, method):
        def handle(_):
            try:
                method()
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.status.value = '<b>OB coverage:</b> '+escape(str(error))
        return handle

    def path(self):
        from .paths import resolve_local_path
        value = self.recipe_path.value.strip()
        if not value:
            raise ValueError('Enter a recipe filename first.')
        base = Path(self.gui.data_path.value or '.').expanduser()
        return Path(resolve_local_path(value,base,field='OB coverage recipe'))

    def load(self):
        path = self.path()
        original = path.read_bytes()
        recipe = json.loads(original)
        from .ob_footprint_recipe import parse_recipe
        parse_recipe(recipe, path.parent)
        primary, target = dict(recipe['primary']), recipe['target']
        self.mode.value = recipe['mode']
        self.rows.value,self.columns.value = recipe['grid_shape']
        for fields, circle in ((self.foil,primary.pop('circle')), (self.target,target.get('circle',{}))):
            for field,key in zip(fields,('x','y','radius')):
                field.value = circle.get(key,0)
        self.guard.value = primary.pop('guard_px')
        self.filter_radius.value = primary.pop('filter_radius_px')
        self.acquisition.value = primary.pop('acquisition_id')
        self.registration.value = recipe['registration_evidence']
        self.edge.value = primary.pop('edge_evidence')
        self.mask.value = target.get('mask','')
        self.excluded.value = recipe.get('exclusion_mask','')
        basic = {'mode','grid_shape','target','version','registration_evidence','primary','exclusion_mask'}
        extra = {k:v for k,v in recipe.items() if k not in basic}
        extra['primary'] = primary
        self.extra.value = json.dumps(extra,indent=2)
        self.loaded,self.original = path,original
        self.status.value = 'Loaded '+escape(path.name)

    def draft(self):
        extra = json.loads(self.extra.value or '{}')
        if not isinstance(extra,dict):
            raise ValueError('Additional settings must be a JSON object.')
        def circle(fields):
            return dict(zip(('x','y','radius'),(f.value for f in fields)))
        recipe = deepcopy(extra)
        primary = recipe.setdefault('primary',{})
        primary['filter_radius_px'] = self.filter_radius.value
        primary.update(acquisition_id=self.acquisition.value.strip(),circle=circle(self.foil),
                       guard_px=self.guard.value,edge_evidence=self.edge.value.strip())
        recipe.update(version=1,mode=self.mode.value,grid_shape=[self.rows.value,self.columns.value],
                      registration_evidence=self.registration.value.strip(),
                      target=({'mask':self.mask.value.strip()} if self.mask.value.strip() else {'circle':circle(self.target)}))
        if self.excluded.value.strip():
            recipe['exclusion_mask'] = self.excluded.value.strip()
        return recipe

    def preview(self):
        import matplotlib.pyplot as plt
        from .ob_footprint_recipe import read_native_tiff
        image = read_native_tiff(self.overlay.value) if self.overlay.value.strip() else None
        base = self.path().parent if self.recipe_path.value.strip() else Path(self.gui.data_path.value or '.')
        fig,covered,total = geometry_preview(self.draft(),base,image)
        try:
            with self.output:
                self.output.clear_output(wait=True)
                self.gui.display(fig)
        finally:
            plt.close(fig)
        self.status.value = (f'Declared overlap before reference QC: {covered:,} / {total:,} target pixels '
                             f'({100*covered/total:.1f}%). See the processing report for accepted support.')

    def save(self):
        from .config import _atomic_bytes
        path = self.path()
        if path.suffix.lower() != '.json':
            raise ValueError('Choose a .json filename for the OB coverage recipe.')
        recipe = self.draft()
        if any(not value for value in (self.acquisition.value.strip(),self.edge.value.strip(),self.registration.value.strip())):
            raise ValueError('Enter the acquisition ID, guard evidence and detector registration evidence.')
        if path.exists() and (path!=self.loaded or path.read_bytes()!=self.original):
            raise ValueError('Load the existing recipe before editing it, or choose a new filename.')
        from .ob_footprint_recipe import parse_recipe
        parse_recipe(recipe, path.parent)
        payload = (json.dumps(recipe,indent=2,allow_nan=False)+'\n').encode()
        _atomic_bytes(path,payload)
        self.loaded,self.original = path,payload
        self.status.value = 'Saved '+escape(str(path))+'; processing preflight checks the recipe and reference sources.'
