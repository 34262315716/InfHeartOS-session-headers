"""Approved statistics design composed exclusively from shared data components."""
from __future__ import annotations

from slimgui import imgui

from .....i18n import _T
from ...paint import draw_smooth_gradient_rect_filled
from . import demo
from .chart import ChartMode, TimeSeriesChart
from .common import ComponentCanvas, Phase, Rect
from .metric import MetricCard
from .progress import TaskProgress
from .table import DataTable, TableSpec, TableState


class AnalyticsGallery:
    """Demo-only state: no task service, account client or provider dependency."""

    def __init__(self) -> None:
        self.page = "overview"
        self.phase: Phase = "ready"
        self.chart_mode: ChartMode = "line"
        self.paused = False
        self.table_state = TableState()
        self.regions: dict[str, Rect] = {}
        self.canvas = ComponentCanvas(regions=self.regions)

    def _header(self, rect: Rect) -> None:
        c, u = self.canvas, self.canvas.unit
        badge_w = 76 * u
        title = Rect(rect.x + 10*u, rect.y + 10*u, rect.w - badge_w - 28*u, 43*u)
        c.box(title, "raised", 45)
        inside = title.inset(3*u)
        draw_smooth_gradient_rect_filled(c.dl, inside.pmin, inside.pmax,
                                         c.colors["title_left"], c.colors["title_right"], 42*u,
                                         target="surfaces")
        icon = Rect(title.x + 4*u, title.y + 4*u, 35*u, 35*u)
        c.box(icon, "header", 45)
        c.glyph("chart", icon.inset(7*u))
        c.text(Rect(icon.right + 9*u, title.y, 88*u, title.h), _T('Analytics'), 16)
        if title.w > 310*u:
            c.text(Rect(icon.right + 102*u, title.y, 65*u, title.h), "STATS", 11, "muted")
            for index in range(min(8, max(0, int((title.w / u - 235) / 27)))):
                x = title.right - (20 + index * 27)*u
                y = title.y + title.h*.5
                tint = imgui.get_color_u32(c.colors["text"])
                if index % 3 == 0:
                    c.dl.add_circle_filled((x,y+5*u), 4*u, tint)
                elif index % 3 == 1:
                    c.dl.add_quad_filled((x,y-9*u),(x+5*u,y-4*u),(x,y+u),(x-5*u,y-4*u),tint)
                else:
                    c.glyph("close", Rect(x-5*u,y-5*u,10*u,10*u))
        badge = Rect(rect.right - badge_w - 10*u, rect.y + 15*u, badge_w, 32*u)
        c.box(badge, "raised", 45)
        c.text(badge, _T('Demo Data'), 10, align=(.5,.5))

    def _navigation(self, rect: Rect, narrow: bool) -> None:
        c, u = self.canvas, self.canvas.unit
        c.box(rect, "sidebar", 18)
        if not narrow:
            c.text(Rect(rect.x, rect.y+10*u, rect.w, 17*u), "STUDIO", 9, "muted", (.5,.5))
        for index, (key, label, glyph) in enumerate((("overview", _T('Statistics'), "chart"),
                                                    ("library", _T('Components'), "components"))):
            button = (Rect(rect.x+(6+index*96)*u, rect.y+5*u, 90*u, 34*u) if narrow else
                      Rect(rect.x+8*u, rect.y+(35+index*69)*u, rect.w-16*u, 61*u))
            if c.hit("nav:" + key, button):
                self.page = key
            selected = self.page == key
            c.box(button, "purple" if selected else "hover" if c.hover(button) else "raised", 14)
            if narrow:
                c.glyph(glyph, Rect(button.x+12*u, button.y+8*u, 18*u, 18*u))
                c.text(Rect(button.x+37*u, button.y, button.w-42*u, button.h), label, 11)
            else:
                c.glyph(glyph, Rect(button.x+(button.w-22*u)/2,button.y+8*u,22*u,22*u))
                c.text(Rect(button.x, button.y+34*u,button.w,18*u),label,11,align=(.5,.5))
        if not narrow:
            tag = Rect(rect.x+12*u,rect.bottom-61*u,rect.w-24*u,20*u)
            c.box(tag,"accent",8,False)
            c.text(tag,_T('Workshop'),10,"on_accent",(.5,.5))
            c.text(Rect(rect.x,tag.bottom+4*u,rect.w,18*u),"InfHeartOS",9,"muted",(.5,.5))

    def _page_head(self, rect: Rect) -> None:
        c, u = self.canvas, self.canvas.unit
        c.box(rect, "header")
        title = _T('Shared Components') if self.page == "library" else _T('Tasks and Usage')
        subtitle = _T('Shared components for different workflows') if self.page == "library" else _T('Task performance and official chat usage')
        badge_w = 92*u if rect.w > 350*u else 66*u
        c.text(Rect(rect.x+14*u,rect.y+10*u,rect.w-badge_w-36*u,25*u),title,17)
        c.text(Rect(rect.x+14*u,rect.y+39*u,rect.w-28*u,18*u),subtitle,11,"muted")
        badge = Rect(rect.right-badge_w-12*u,rect.y+12*u,badge_w,29*u)
        c.box(badge,"raised",45)
        c.text(badge,_T('4 Core Components') if self.page == "library" else _T('Last 7 Days'),10,align=(.5,.5))

    def _chart(self, rect: Rect, phase: Phase) -> None:
        result = TimeSeriesChart.draw(self.canvas, "chart", rect, demo.chart(), self.chart_mode, phase)
        self.chart_mode = result.mode
        if result.retry:
            self.phase = "ready"

    def _progress(self, rect: Rect, phase: Phase, *, compact: bool) -> None:
        result = TaskProgress.draw(self.canvas, "progress", rect, demo.progress(self.paused), phase, compact=compact)
        if result.action:
            self.paused = not self.paused
        if result.retry:
            self.phase = "ready"

    def _table(self, rect: Rect, spec: TableSpec, phase: Phase) -> None:
        result = DataTable.draw(self.canvas, "table", rect, spec, self.table_state, phase)
        self.table_state = result.state
        if result.retry:
            self.phase = "ready"

    def _specimen_label(self, rect: Rect, title: str, code: str) -> None:
        c = self.canvas
        c.text(Rect(rect.x,rect.y,rect.w*.52,rect.h),title,11,"muted")
        c.text(Rect(rect.x+rect.w*.52,rect.y,rect.w*.48,rect.h),code,10,"muted",(1,.5))

    def draw(self, unit: float = 1.0) -> None:
        c = self.canvas
        c.unit = unit
        u = unit
        x, y = imgui.get_cursor_screen_pos()
        width = max(160*u, imgui.get_content_region_avail()[0])
        narrow, small = width <= 760*u, width <= 550*u
        main_x = x + (10 if narrow else 90)*u
        main_y = y + (122 if narrow else 66)*u
        main_w = width - (20 if narrow else 104)*u
        spec = demo.table(self.paused)
        phase: Phase = self.phase if self.page == "library" else "ready"
        table_h = DataTable.height(c, main_w, spec, self.table_state, phase)
        progress_h = TaskProgress.height(c,main_w,compact=True)
        if self.page == "overview":
            body_h = (72+17+110+16+304+13+17+32)*u+progress_h+table_h
        else:
            # State controls, specimen stacking and semantic swatches wrap
            # independently; reserve each extra row before painting the shell.
            body_h = (887 + (25 if main_w < 380*u else 0)
                      + (211 if small else 0) + (24 if main_w < 296*u else 0))*u + table_h
        height = max((920 if not narrow else 1020)*u,main_y-y+body_h+16*u)
        outer = Rect(x,y,width,height)
        c.record("layout:outer",outer)
        c.box(outer,"bg",18)
        self._header(outer)
        nav = Rect(x+10*u,y+66*u,width-20*u,44*u) if narrow else Rect(x+8*u,y+66*u,70*u,height-80*u)
        self._navigation(nav,narrow)
        self._page_head(Rect(main_x,main_y,main_w,72*u))
        current_y = main_y+89*u
        # A page change is reflected fully on the next frame, retaining all
        # selection/filter/chart state and without making any service request.
        if self.page == "overview":
            strip = Rect(main_x,current_y,main_w,110*u)
            c.box(strip,"surface")
            for index, metric in enumerate(demo.metrics()):
                card = Rect(strip.x+index*strip.w/3,strip.y,strip.w/3,strip.h)
                MetricCard.draw(c,"metric:"+str(index),card,metric,framed=False)
                if index:
                    c.dl.add_line((card.x,card.y+3*u),(card.x,card.bottom-3*u),
                                  imgui.get_color_u32(c.colors["track"]),u)
            current_y += 126*u
            self._chart(Rect(main_x,current_y,main_w,304*u),"ready")
            current_y += 317*u
            self._progress(Rect(main_x,current_y,main_w,progress_h),"ready",compact=True)
            current_y += progress_h+17*u
            self._table(Rect(main_x,current_y,main_w,table_h),demo.table(self.paused),"ready")
            current_y += table_h
        else:
            c.text(Rect(main_x,current_y,80*u,22*u),_T('Component States'),12,"muted")
            group_w = min(272*u,main_w)
            group_y = current_y+(25*u if main_w<380*u else 0)
            group = Rect(main_x+main_w-group_w,group_y,group_w,40*u)
            c.box(group,"bg",22)
            for index,(key,label) in enumerate((("ready",_T('Normal')),("loading",_T('Loading')),
                                                 ("empty",_T('No data')),("error",_T('Failed')))):
                button=Rect(group.x+6*u+index*(group.w-12*u)/4,group.y+6*u,(group.w-12*u)/4,28*u)
                if c.button("phase:"+key,button,label,selected=self.phase==key,quiet=True):
                    self.phase=key
            phase=self.phase
            current_y=group.bottom+26*u
            half=(main_w-16*u)/2 if not small else main_w
            self._specimen_label(Rect(main_x,current_y,half,23*u),_T('Metric Cards'),"MetricCard")
            if MetricCard.draw(c,"metric",Rect(main_x,current_y+23*u,half,188*u),demo.metrics()[0],phase,large=True):
                self.phase="ready"
            progress_x=main_x if small else main_x+half+16*u
            progress_y=current_y+211*u if small else current_y
            self._specimen_label(Rect(progress_x,progress_y,half,23*u),_T('Task Progress'),"TaskProgress")
            self._progress(Rect(progress_x,progress_y+23*u,half,240*u),phase,compact=False)
            current_y=progress_y+279*u
            self._specimen_label(Rect(main_x,current_y,main_w,23*u),_T('Trend / Bars'),"TimeSeriesChart")
            self._chart(Rect(main_x,current_y+23*u,main_w,304*u),phase)
            current_y+=343*u
            self._specimen_label(Rect(main_x,current_y,main_w,23*u),_T('Sort / Filter / Details'),"DataTable")
            self._table(Rect(main_x,current_y+23*u,main_w,table_h),spec,phase)
            current_y+=table_h+46*u
            c.text(Rect(main_x,current_y,52*u,22*u),_T('Semantic Colors'),11,"muted")
            swatch_columns = 4 if main_w >= 296*u else 2
            for index,(tone,label) in enumerate((("chart",_T('Complete')),("purple",_T('Queue')),
                                                 ("warning",_T('Pause')),("danger",_T('Failed')))):
                sx=main_x+(60+(index%swatch_columns)*57)*u
                sy=current_y+(index//swatch_columns)*24*u
                c.box(Rect(sx,sy+5*u,11*u,11*u),tone,3,False)
                c.text(Rect(sx+16*u,sy,38*u,22*u),label,11,"muted")
            current_y+=(28 if swatch_columns == 4 else 52)*u
        footer=Rect(main_x,current_y+14*u,main_w,22*u)
        c.text(Rect(footer.x,footer.y,footer.w*.45,footer.h),"INFHEARTOS / STUDIO",10,"muted")
        c.text(Rect(footer.x+footer.w*.45,footer.y,footer.w*.55,footer.h),
               _T('Demo data · Local interactive preview'),10,"muted",(1,.5))
        c.record("layout:footer",footer)
        # Native item allocation is required for correct scrolling/clipping.
        imgui.set_cursor_screen_pos((x,y))
        imgui.dummy((width,max(height,footer.bottom-y+16*u)))
