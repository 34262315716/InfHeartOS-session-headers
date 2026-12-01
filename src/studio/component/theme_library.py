"""Theme collections inside the production library, independent of generation."""
from __future__ import annotations

from typing import TYPE_CHECKING
from slimgui import imgui
from ..gui.asset_browser_chrome import draw_browser_button
from ..gui.components.theme_cards import ThemeCover, ThemeProductionRow, draw_theme_cover, draw_theme_row
from ..gui.material_symbols import material_icon
from ..gui.paint import draw_ellipsized_text
from ..gui.app.themes.asset_browser import asset_browser_colors
from ...i18n import _T

if TYPE_CHECKING:
    from .asset_browser import AssetBrowser


class ThemeLibraryView:
    def __init__(self, browser: AssetBrowser) -> None:
        self.browser = browser
        self.controls: dict[str, tuple] = {}

    def button(self, key: str, text: str, width: float, *, active: bool = False, tone: str = '') -> bool:
        clicked = draw_browser_button('##ThemeLibrary:' + key, _T(text, 'ThemeCollection'), width,
                                      unit=self.browser.unit, active=active, tone=tone)
        lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        self.controls[key] = (*lo, hi[0]-lo[0], hi[1]-lo[1])
        return clicked

    def draw(self, width: float, height: float) -> None:
        browser = self.browser
        state, unit = browser.state, browser.unit
        collection = browser.snapshot.collections.get(state.theme_key)
        if collection is None or not collection.theme:
            state.theme_key = ''
            self.draw_collections(width, height)
            return
        start = imgui.get_cursor_screen_pos()
        if self.button('back', 'Collections', 115*unit):
            state.theme_key, state.preview = '', ''
            browser.viewer.suspend()
            return
        imgui.same_line()
        title_start = imgui.get_cursor_screen_pos()
        inline = width > 480*unit
        title_width = max(1, width - (290 if inline else 130)*unit)
        title_height = imgui.get_frame_height()
        draw_ellipsized_text(imgui.get_window_draw_list(), title_start,
                            (title_start[0]+title_width, title_start[1]+title_height),
                            collection.name, asset_browser_colors()['text'], align=(0,.5))
        imgui.dummy((title_width, title_height))
        if inline:
            imgui.set_cursor_screen_pos((start[0]+width-155*unit, start[1]))
        if self.button('continue', 'Continue generation', min(width,155*unit), tone='reference_action'):
            browser.app.theme_panel.continue_theme(collection.id)
            return
        tabs = (('overview','Overview'),('assets','Assets'),('scenes','Scenes'),('plan','Production plan'),('settings','Theme settings'))
        minimum = max(imgui.calc_text_size(_T(label, 'ThemeCollection'))[0] for _, label in tabs) + 24*unit
        columns = min(len(tabs), max(1, int((width+8*unit)/(minimum+8*unit))))
        tab_width = (width-8*unit*(columns-1))/columns
        for index,(key,label) in enumerate(tabs):
            if index % columns:
                imgui.same_line()
            if self.button('tab:'+key,label,tab_width,active=state.theme_tab==key):
                state.theme_tab=key
                state.preview=''
                browser.viewer.suspend()
        content = imgui.get_cursor_screen_pos()
        remaining = max(1,height-content[1]+start[1])
        if state.theme_tab == 'assets':
            state.category=collection.id
            # This is the original grid, menus, viewer, inspector and drag owner.
            browser._draw_assets(content, width, remaining)
            return
        imgui.begin_child('##ThemeLibraryContent',(width,remaining))
        try:
            theme=collection.theme
            plan=theme.get('plan',{})
            if state.theme_tab == 'settings':
                imgui.text_wrapped(theme['brief'])
                imgui.spacing()
                imgui.text_wrapped(plan.get('style',''))
                for assumption in plan.get('assumptions',[]):
                    imgui.text_wrapped(assumption)
                return
            if state.theme_tab == 'plan':
                for slot in plan.get('slots',[]):
                    draw_theme_row(ThemeProductionRow(slot['id'],slot['name'],_T(slot['route'].capitalize(), 'ThemeCollection'),
                        _T('Ready' if slot['id'] in theme['results'] else 'Pending', 'ThemeCollection'),slot['sample']),width,unit=unit,interactive=False)
                if not plan:
                    imgui.text_disabled(_T('No production plan yet', 'ThemeCollection'))
                return
            if state.theme_tab == 'overview':
                imgui.text_wrapped(plan.get('style',theme['brief']))
                imgui.spacing()
            scenes=plan.get('scenes',[])
            for scene in scenes:
                receipt=theme['scenes'].get(scene['id'],{})
                status=_T('Saved', 'ThemeCollection') if receipt.get('asset_id') else _T('Graybox' if receipt.get('graybox') else 'Assembled', 'ThemeCollection') if receipt else _T('Pending', 'ThemeCollection')
                image = self.cover_image(receipt.get('asset_id', ''))
                if draw_theme_cover(ThemeCover(scene['id'],scene['name'],status,image),min(width,330*unit),unit=unit):
                    if receipt.get('asset_id'):
                        state.category=collection.id
                        state.theme_tab='assets'
                        row = next((r for r in browser.rows if r.managed and r.managed.id == receipt['asset_id']), None)
                        if row:
                            state.selected=[row.key]
                            state.preview=row.key
                    else:
                        browser.app.theme_panel.continue_theme(collection.id)
            if not scenes:
                imgui.text_disabled(_T('No scenes yet', 'ThemeCollection'))
            if state.theme_tab == 'overview':
                ready=len(theme['results'])
                imgui.text(_T('{ready} / {total} assets ready', 'ThemeCollection').format(ready=ready,total=len(plan.get('slots',[]))))
                if self.button('assets','Browse collection assets',min(width,250*unit)):
                    state.theme_tab='assets'
        finally:
            imgui.end_child()

    def draw_collections(self, width: float, height: float) -> None:
        browser=self.browser
        unit=browser.unit
        start=imgui.get_cursor_screen_pos()
        if self.button('new','New theme',min(width,145*unit),tone='import_action'):
            browser.app.theme_panel.new()
            browser.app.theme_panel.continue_new()
            return
        imgui.begin_child('##ThemeCollectionCovers',(width,max(1,height-40*unit)))
        try:
            query=browser.state.search.casefold().strip()
            order = browser.state.sort
            sort_key = (lambda c: c.name.casefold()) if order == 'name' else (lambda c: c.theme.get('updated_at', 0) if order == 'modified' else c.created_at)
            descending = order not in {'name', 'oldest'}
            collections=sorted((c for c in browser.snapshot.collections.values() if c.theme and query in (c.name+' '+c.theme['brief']).casefold()),
                               key=sort_key, reverse=descending != browser.state.sort_reverse)
            columns=max(1,int(width/(235*unit)))
            gap=12*unit
            card_width=(width-gap*(columns-1))/columns
            for index,collection in enumerate(collections):
                if index%columns:
                    imgui.same_line()
                theme=collection.theme
                image=''
                scene_assets = [receipt.get('asset_id', '') for receipt in theme['scenes'].values()]
                for key in scene_assets + list(theme['results'].values()) + theme['references']:
                    image = self.cover_image(key)
                    if image:
                        break
                status=_T('{ready} / {total} assets ready', 'ThemeCollection').format(ready=len(theme['results']),total=len(theme.get('plan',{}).get('slots',[])))
                if draw_theme_cover(ThemeCover(collection.id,collection.name,status,image),card_width,unit=unit):
                    browser.state.theme_key=collection.id
                    browser.state.theme_tab='overview'
                    browser.state.preview=''
                    browser.viewer.suspend()
            if not collections:
                imgui.text_disabled(_T('No theme collections yet', 'ThemeCollection'))
        finally:
            imgui.end_child()

    def cover_image(self, key: str) -> str:
        browser = self.browser
        asset = browser.snapshot.assets.get(key)
        if asset is None or asset.hidden:
            return ''
        if asset.media_type.value == 'image':
            return str(browser.service.store.managed_path(asset))
        if asset.media_type.value == 'model':
            return browser.service.model_previews.request(asset, browser.app) or ''
        return ''
