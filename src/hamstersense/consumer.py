"""Consumer screens (home dashboard, profile, daily check-in, diary) as widgets, attached to the existing ``App``.

Data: ``animals.AnimalStore`` (private, atomic JSON; Google Drive after the same opt-in as the history). Lights: ``health.rules`` (no model).
The existing video analysis, history and scientific report stay reachable from the expert section.
"""
from __future__ import annotations

import io
import shutil
from datetime import date
from pathlib import Path

from hamstersense import animals as A
from hamstersense import engines as ENG
from hamstersense import home as Hm
from hamstersense.techlog import read_log
from hamstersense.health import knowledge as K
from hamstersense.health import rules as R
from hamstersense.health.domains import DOMAINS, Light, domain_name
from hamstersense.i18n import e, tr
from hamstersense.ui_theme import banner


class Consumer:
    def __init__(self, app):
        self.app = app
        self.w = app.w
        self.local = A.AnimalStore(app.root / "animals", "this session")
        self.animal_id: str | None = None
        self.msg_kind = ""
        self.confirm_delete = False
        self._build()
        self._select_default()

    # ---------------------------------------------------------------- stores
    @property
    def store(self) -> A.AnimalStore:
        d = self.app.history.drive
        return A.AnimalStore(Path(d.base).parent / "animals", "Google Drive") if d is not None else self.local

    @property
    def on_drive(self) -> bool:
        return self.app.history.drive is not None

    def sync_to_drive(self) -> int:
        """Copy animals that exist only in this session into the Drive store (after the person connected Drive). Never overwrites, never raises."""
        n = 0
        try:
            if not self.on_drive:
                return 0
            dst = self.store
            dst.ensure()
            have = {p["id"] for p in dst.list()}
            for p in self.local.list():
                if p["id"] not in have:
                    shutil.copytree(self.local.base / p["id"], dst.base / p["id"])
                    n += 1
        except Exception as ex:  # noqa: BLE001
            self.app.last_error = ex
        return n

    def after_drive(self) -> None:
        """The person connected Google Drive: bring this session's animals along, then show the Drive copy."""
        self.sync_to_drive()
        self._select_default()
        self.render_home()

    def _select_default(self) -> None:
        try:
            self.sync_to_drive()
            ps = self.store.list()
        except Exception as ex:  # noqa: BLE001
            self.app.last_error = ex
            ps = []
        ids = [p["id"] for p in ps]
        if self.animal_id not in ids:
            self.animal_id = ids[0] if ids else None

    # ---------------------------------------------------------------- widgets
    def _build(self) -> None:
        w, a = self.w, self.app
        full = w.Layout(width="100%")
        b = a._btn
        # home
        self.h_msg = w.HTML(layout=full)
        self.h_switch = w.Dropdown(options=[("", "")], value="", layout=w.Layout(width="100%", display="none"))  # own Layout: its display is toggled
        self.h_profile, self.h_overall, self.h_key, self.h_doms, self.h_where = (w.HTML(layout=full) for _ in range(5))
        self.card_profile = w.VBox([self.h_profile, self.h_switch], layout=full)
        self.card_overall = w.VBox([self.h_overall], layout=full)
        self.card_key = w.VBox([self.h_key], layout=full)
        self.card_doms = w.VBox([self.h_doms], layout=full)
        for c in (self.card_profile, self.card_overall, self.card_key, self.card_doms):
            c.add_class("hs-card")
            c.add_class("hs-stack")
        self.h_new = b("hs-primary", "plus")
        self.h_edit = b("hs-ghost", "paw")
        self.h_checkin = b("hs-primary", "check")
        self.h_weight = b("hs-secondary", "chart")
        self.h_diary = b("hs-secondary", "report")
        self.h_drive = b("hs-ghost", "cloud")
        self.h_video = b("hs-ghost", "film")
        self.h_hist = b("hs-ghost", "clock")
        self.h_find = b("hs-ghost", "paw")
        self.h_trend, self.h_vetb, self.h_filmb, self.h_aboutb = (w.HTML(layout=full) for _ in range(4))
        self.d_trend = A_Disc(a, "chart", [self.h_trend])
        self.d_vet = A_Disc(a, "alert", [self.h_vetb])
        self.d_film = A_Disc(a, "film", [self.h_filmb])
        self.d_about = A_Disc(a, "info", [self.h_aboutb])
        self.x_intro, self.x_auto, self.x_engine, self.x_diag = (w.HTML(layout=full) for _ in range(4))
        self.d_expert = A_Disc(a, "flask", [self.x_intro, self.x_auto, self.x_engine, self.h_video, self.h_find, self.h_hist, self.x_diag])
        self.empty_html = w.HTML(layout=full)
        self.empty_card = w.VBox([self.empty_html, self.h_new], layout=full)
        self.empty_card.add_class("hs-card")
        self.empty_card.add_class("hs-stack")
        self.home_body = w.VBox([], layout=full)
        self.home_body.add_class("hs-stack")
        a.screens["home"] = w.VBox([self.h_msg, self.home_body], layout=full)
        # profile form
        self.p_name = w.Text(layout=full)
        self.p_species = w.Dropdown(options=[("", "other")], layout=full)
        self.p_sex = w.Dropdown(options=[("", "unknown")], layout=full)
        self.p_birth = w.DatePicker(layout=full)
        self.p_weight = w.FloatText(value=0.0, layout=full)
        self.p_notes = w.Textarea(layout=full)
        self.p_title = w.HTML(layout=full)
        self.p_msg = w.HTML(layout=full)
        self.p_save, self.p_back = b("hs-primary", "check"), b("hs-ghost", "back")
        self.p_del, self.p_del_yes = b("hs-ghost", "trash"), b("hs-secondary", "trash")
        self.p_del.layout = w.Layout(width="100%", display="none")  # own Layouts: their display is toggled
        self.p_del_yes.layout = w.Layout(width="100%", display="none")
        lbl = lambda: w.HTML(layout=full)  # noqa: E731
        self.p_lbls = [lbl() for _ in range(6)]
        form = [self.p_title, self.p_msg]
        for lb, fld in zip(self.p_lbls, (self.p_name, self.p_species, self.p_sex, self.p_birth, self.p_weight, self.p_notes)):
            form += [lb, fld]
        self.p_card = w.VBox(form, layout=full)
        self.p_card.add_class("hs-card")
        self.p_card.add_class("hs-stack")
        a.screens["animal"] = w.VBox([self.p_card, self.p_save, self.p_back, self.p_del, self.p_del_yes], layout=full)
        # check-in
        self.c_title, self.c_intro, self.c_msg = (w.HTML(layout=full) for _ in range(3))
        self.c_nothing: dict[str, object] = {}
        self.c_signs: dict[str, object] = {}
        self.c_heads: dict[str, object] = {}
        cards = []
        for d in DOMAINS:
            if d == "weight":
                continue
            head = w.HTML(layout=full)
            self.c_heads[d] = head
            nothing = w.Checkbox(value=False, indent=False, layout=full)
            self.c_nothing[d] = nothing
            boxes = []
            for s in (x for x in K.SIGNS if x.domain == d):
                cb = w.Checkbox(value=False, indent=False, layout=full)
                self.c_signs[s.id] = cb
                boxes.append(cb)
            card = w.VBox([head, nothing] + boxes, layout=full)
            card.add_class("hs-card")
            card.add_class("hs-stack")
            cards.append(card)
        self.c_note = w.Textarea(layout=full)
        self.c_save, self.c_back = b("hs-primary", "check"), b("hs-ghost", "back")
        self.c_weight_hint = w.HTML(layout=full)
        a.screens["checkin"] = w.VBox([self.c_title, self.c_intro, self.c_msg] + cards + [self.c_weight_hint, self.c_note, self.c_save, self.c_back], layout=full)
        # diary
        self.d_title, self.d_msg, self.d_list_head = (w.HTML(layout=full) for _ in range(3))
        self.d_w = w.FloatText(value=0.0, layout=full)
        self.d_w_btn = b("hs-primary", "check")
        self.d_note = w.Textarea(layout=full)
        self.d_note_btn = b("hs-secondary", "check")
        self.d_entries = w.VBox([], layout=full)
        self.d_entries.add_class("hs-stack")
        self.d_back = b("hs-ghost", "back")
        self.d_card = w.VBox([self.d_title, self.d_w, self.d_w_btn, self.d_note, self.d_note_btn], layout=full)
        self.d_card.add_class("hs-card")
        self.d_card.add_class("hs-stack")
        a.screens["diary"] = w.VBox([self.d_msg, self.d_card, self.d_list_head, self.d_entries, self.d_back], layout=full)
        for sc in ("home", "animal", "checkin", "diary"):
            a.screens[sc].add_class("hs-stack")
        # wiring
        for dsc in (self.d_trend, self.d_vet, self.d_film, self.d_about, self.d_expert):
            dsc.button.on_click(dsc.toggle)
        self.h_new.on_click(lambda _b: self.open_profile(new=True))
        self.h_drive.on_click(lambda _b: a._on_drive())
        self.h_edit.on_click(lambda _b: self.open_profile(new=False))
        self.h_checkin.on_click(lambda _b: self.open_checkin())
        self.h_weight.on_click(lambda _b: self.open_diary())
        self.h_diary.on_click(lambda _b: self.open_diary())
        self.h_video.on_click(lambda _b: a._go("upload"))
        self.h_hist.on_click(lambda _b: a._open_history())
        self.h_find.on_click(lambda _b: a.find.open())
        self.h_switch.observe(self._on_switch, names="value")
        self.p_save.on_click(lambda _b: self.save_profile())
        self.p_back.on_click(lambda _b: self.go_home())
        self.p_del.on_click(lambda _b: self._ask_delete())
        self.p_del_yes.on_click(lambda _b: self.delete_animal())
        self.c_save.on_click(lambda _b: self.save_checkin())
        self.c_back.on_click(lambda _b: self.go_home())
        self.d_w_btn.on_click(lambda _b: self.save_weight())
        self.d_note_btn.on_click(lambda _b: self.save_note())
        self.d_back.on_click(lambda _b: self.go_home())
        for d in self.c_nothing:
            self.c_nothing[d].observe(lambda ch, d=d: self._nothing_changed(d, ch), names="value")
        for sid, cb in self.c_signs.items():
            cb.observe(lambda ch, sid=sid: self._sign_changed(sid, ch), names="value")

    # ---------------------------------------------------------------- texts
    def retext(self) -> None:
        L = self.app.lang
        t = lambda k, **kw: tr(L, k, **kw)  # noqa: E731
        self.h_new.description = t("c_profile_new")
        self.h_edit.description = t("c_profile_edit")
        self.h_checkin.description = t("c_act_checkin")
        self.h_weight.description = t("c_act_weight")
        self.h_diary.description = t("c_act_diary")
        self.h_drive.description = t("drive_btn")
        self.h_video.description = t("c_act_video")
        self.h_hist.description = t("c_act_history")
        self.h_find.description = t("f_open")
        self.d_trend.button.description = t("c_d_trend")
        self.d_vet.button.description = t("c_d_vet")
        self.d_film.button.description = t("c_d_film")
        self.d_about.button.description = t("c_d_about")
        self.d_expert.button.description = t("c_d_expert")
        self.empty_html.value = f'<div class="hs-h1">{e(t("c_no_animal_t"))}</div><div class="hs-sub">{e(t("c_no_animal_b"))}</div>'
        self.h_filmb.value = Hm.film_html(L)
        self.h_aboutb.value = Hm.about_html(L)
        self.x_intro.value = f'<div class="hs-small">{e(t("c_expert_intro"))}</div>'
        for lb, k in zip(self.p_lbls, ("c_f_name", "c_f_species", "c_f_sex", "c_f_birth", "c_f_weight", "c_f_notes")):
            lb.value = f'<div class="hs-label">{e(t(k))}</div>'
        self.p_species.options = [(t(f"c_sp_{s}"), s) for s in A.SPECIES]
        self.p_sex.options = [(t(f"c_sx_{s}"), s) for s in A.SEXES]
        self.p_save.description = t("c_profile_save")
        self.p_back.description = t("c_back")
        self.p_del.description = t("c_profile_delete")
        self.p_del_yes.description = t("c_profile_delete_yes")
        self.c_title.value = f'<div class="hs-h1">{e(t("c_ci_title"))}</div>'
        self.c_intro.value = f'<div class="hs-sub">{e(t("c_ci_intro"))}</div>'
        for d, head in self.c_heads.items():
            head.value = f'<div class="hs-h3">{e(domain_name(d, L))}</div>'
            self.c_nothing[d].description = t("c_ci_nothing")
        for sid, cb in self.c_signs.items():
            s = K.SIGN_BY_ID[sid]
            cb.description = s.it if L == "it" else s.en
        self.c_note.placeholder = t("c_ci_note")
        self.c_save.description = t("c_ci_save")
        self.c_back.description = t("c_back")
        self.c_weight_hint.value = f'<div class="hs-small">{e(t("c_ci_weight_hint"))}</div>'
        self.d_title.value = f'<div class="hs-h1">{e(t("c_di_title"))}</div>'
        self.d_w.description = t("c_di_weight")
        self.d_w_btn.description = t("c_di_weight_add")
        self.d_note.placeholder = t("c_di_note")
        self.d_note_btn.description = t("c_di_note_add")
        self.d_back.description = t("c_back")
        self.d_list_head.value = f'<div class="hs-h2">{e(t("c_di_list"))}</div>'
        self.render_home()
        if self.app.screen == "diary":
            self.render_diary()

    # ---------------------------------------------------------------- data helpers
    def profile(self) -> dict | None:
        try:
            return self.store.profile(self.animal_id) if self.animal_id else None
        except A.AnimalError:
            return None

    def diary(self) -> dict:
        return self.store.diary(self.animal_id) if self.animal_id else A.empty_diary()

    def evaluate(self, today: date | None = None) -> dict:
        return R.evaluate(self.diary(), today, lang=self.app.lang)

    def photo_bytes(self) -> bytes | None:
        try:
            p = self.store.base / self.animal_id / "photo.jpg" if self.animal_id else None
            return p.read_bytes() if p and p.is_file() else None
        except OSError:
            return None

    def photo_meta(self) -> dict | None:
        if not self.animal_id:
            return None
        return A._read(self.store.base / self.animal_id / "photo.json")

    def _say(self, widget, kind: str, text: str) -> None:
        widget.value = banner(kind, e(text)) if text else ""

    # ---------------------------------------------------------------- navigation
    def go_home(self) -> None:
        self._select_default()
        self.render_home()
        self.app._go("home")

    def render_home(self) -> None:
        L = self.app.lang
        p = self.profile()
        ids = self.store.list() if True else []
        if p is None:
            self.home_body.children = (self.empty_card, self.d_expert.box, self.d_about.box) + (() if self.on_drive else (self.h_drive,))
            self.d_expert.set_children([self.x_intro, self.h_video, self.h_find, self.h_hist, self.x_engine, self.x_diag])
            self._expert_texts(None)
            return
        res = self.evaluate()
        dy = self.diary()
        self.h_profile.value = Hm.profile_html(L, p, self.photo_bytes(), res["weight"])
        opts = [(x["name"], x["id"]) for x in ids]
        self._switching = True
        self.h_switch.options = opts
        self.h_switch.value = self.animal_id
        self.h_switch.layout.display = "flex" if len(opts) > 1 else "none"
        self._switching = False
        self.h_overall.value = Hm.overall_html(L, res)
        self.h_key.value = Hm.key_html(L, res)
        self.h_doms.value = Hm.domains_html(L, res)
        self.h_trend.value = Hm.trend_html(L, dy, res)
        self.h_vetb.value = Hm.vet_html(L, res)
        where = tr(L, "c_where_drive" if self.on_drive else "c_where_local")
        self.h_where.value = f'<div class="hs-small">{e(tr(L, "c_storage", where=where))}</div>'
        self._expert_texts(p)
        self.d_expert.set_children([self.x_intro, self.x_auto, self.x_engine, self.h_video, self.h_find, self.h_hist, self.x_diag])
        self.home_body.children = (self.card_profile, self.card_overall, self.card_key, self.h_checkin, self.h_weight, self.card_doms, self.h_diary,
                                   self.d_trend.box, self.d_vet.box, self.d_film.box, self.d_expert.box, self.d_about.box, self.h_edit, self.h_where) + (() if self.on_drive else (self.h_drive,))

    def _expert_texts(self, p) -> None:
        L = self.app.lang
        self.x_auto.value = Hm.auto_html(L, self.photo_meta())
        eng = ENG.ENGINES[0]
        self.x_engine.value = f'<div class="hs-small">{e(tr(L, "c_expert_engine", e=eng.label, r=eng.role))}<br>{e(eng.note)}</div>'
        log = read_log(self.app.root / "technical.log", 4000)
        self.x_diag.value = (f'<div class="hs-small"><b>{e(tr(L, "c_expert_diag"))}</b></div><pre class="hs-small" style="white-space:pre-wrap;overflow-wrap:anywhere">{e(log)}</pre>'
                             if log else "")

    def _on_switch(self, ch) -> None:
        if getattr(self, "_switching", False) or not ch["new"]:
            return
        self.animal_id = ch["new"]
        self.render_home()

    # ---------------------------------------------------------------- profile
    def open_profile(self, new: bool) -> None:
        L = self.app.lang
        self.p_msg.value = ""
        self.confirm_delete = False
        self.p_del_yes.layout.display = "none"
        self._editing_new = new
        p = None if new else self.profile()
        self.p_title.value = f'<div class="hs-h1">{e(tr(L, "c_profile_new" if p is None else "c_profile_edit"))}</div>'
        self.p_name.value = (p or {}).get("name", "")
        self.p_species.value = (p or {}).get("species", "other")
        self.p_sex.value = (p or {}).get("sex", "unknown")
        b = (p or {}).get("birth_date")
        self.p_birth.value = date.fromisoformat(b) if b else None
        self.p_weight.value = (p or {}).get("weight_g") or 0.0
        self.p_notes.value = (p or {}).get("notes", "")
        self.p_del.layout.display = "none" if p is None else "flex"
        self.app._go("animal")

    def save_profile(self) -> dict | None:
        try:
            old = None if getattr(self, "_editing_new", True) else self.profile()
            prof = A.make_profile(self.p_name.value, self.p_species.value, self.p_sex.value, self.p_birth.value.isoformat() if self.p_birth.value else None,
                                  self.p_weight.value or None, self.p_notes.value, animal_id=(old or {}).get("id"))
            if old:
                prof["created"] = old.get("created", prof["created"])
            self.store.ensure()
            self.store.save_profile(prof)
            self.animal_id = prof["id"]
            if prof.get("weight_g") and not self.store.diary(prof["id"])["weights"]:
                self.store.add_weight(prof["id"], prof["weight_g"])
            self.go_home()
            return prof
        except (A.AnimalError, OSError) as ex:
            self._say(self.p_msg, "bad", str(ex))
            return None

    def _ask_delete(self) -> None:
        self.confirm_delete = True
        self.p_del_yes.layout.display = "flex"

    def delete_animal(self) -> None:
        if self.confirm_delete and self.animal_id:
            self.store.delete_animal(self.animal_id)
            if self.on_drive:
                self.local.delete_animal(self.animal_id)  # no stray local copy that a later Drive sync could bring back
            self.animal_id = None
        self.confirm_delete = False
        self.go_home()

    # ---------------------------------------------------------------- check-in
    def open_checkin(self) -> None:
        for cb in list(self.c_nothing.values()) + list(self.c_signs.values()):
            cb.value = False
        self.c_note.value = ""
        self.c_msg.value = ""
        self.app._go("checkin")

    def _nothing_changed(self, d: str, ch) -> None:
        if ch["new"]:
            for s in K.SIGNS:
                if s.domain == d and self.c_signs[s.id].value:
                    self.c_signs[s.id].value = False

    def _sign_changed(self, sid: str, ch) -> None:
        if ch["new"]:
            d = K.SIGN_BY_ID[sid].domain
            if self.c_nothing[d].value:
                self.c_nothing[d].value = False

    def save_checkin(self) -> dict | None:
        if not self.animal_id:
            return None
        signs = [sid for sid, cb in self.c_signs.items() if cb.value]
        checked = [d for d, cb in self.c_nothing.items() if cb.value] + [K.SIGN_BY_ID[s].domain for s in signs]
        if not checked:
            self._say(self.c_msg, "warn", tr(self.app.lang, "c_ci_empty"))
            return None
        try:
            entry = self.store.add_checkin(self.animal_id, signs, checked, self.c_note.value)
        except (A.AnimalError, OSError) as ex:
            self._say(self.c_msg, "bad", str(ex))
            return None
        self.go_home()
        self._say(self.h_msg, "ok", tr(self.app.lang, "c_ci_saved"))
        return entry

    # ---------------------------------------------------------------- diary
    def open_diary(self) -> None:
        self.d_msg.value = ""
        self.render_diary()
        self.app._go("diary")

    def render_diary(self) -> None:
        L = self.app.lang
        dy = self.diary()
        rows = []
        for kind in ("weights", "checkins", "notes"):
            for x in dy[kind]:
                rows.append((x["date"], kind, x))
        rows.sort(key=lambda r: (r[0], r[2]["id"]), reverse=True)
        kids = []
        for d, kind, x in rows[:40]:
            lab = self.w.HTML(f'<div class="hs-small"><b>{e(d)}</b> · {e(tr(L, "c_owner_entered"))}<br>{e(Hm.diary_entry_text(L, kind, x))}</div>', layout=self.w.Layout(width="100%"))
            btn = self.app._btn("hs-ghost", "trash")
            btn.description = tr(L, "c_di_del")
            btn.on_click(lambda _b, k=kind, i=x["id"]: self.delete_entry(k, i))
            card = self.w.VBox([lab, btn], layout=self.w.Layout(width="100%"))
            card.add_class("hs-card")
            kids.append(card)
        self.d_entries.children = tuple(kids) or (self.w.HTML(f'<div class="hs-small">{e(tr(L, "c_di_empty"))}</div>'),)

    def save_weight(self) -> dict | None:
        try:
            ent = self.store.add_weight(self.animal_id, self.d_w.value)
        except (A.AnimalError, OSError) as ex:
            self._say(self.d_msg, "bad", str(ex))
            return None
        self.d_w.value = 0.0
        self.render_diary()
        self._say(self.d_msg, "ok", tr(self.app.lang, "c_di_weight_saved"))
        return ent

    def save_note(self) -> dict | None:
        try:
            ent = self.store.add_note(self.animal_id, self.d_note.value)
        except (A.AnimalError, OSError) as ex:
            self._say(self.d_msg, "bad", str(ex))
            return None
        self.d_note.value = ""
        self.render_diary()
        self._say(self.d_msg, "ok", tr(self.app.lang, "c_di_note_saved"))
        return ent

    def delete_entry(self, kind: str, entry_id: str) -> None:
        self.store.delete_entry(self.animal_id, kind, entry_id)
        self.render_diary()

    # ---------------------------------------------------------------- video -> photograph (cosmetic crop, automatic observation line)
    def on_analysis_done(self, run) -> None:
        """Save the zoomed, clean representative photograph (and how many frames had landmarks) for the current animal. Never raises."""
        try:
            if not self.animal_id:
                return
            import cv2

            from hamstersense.dashboard import data as D
            from hamstersense.report.zoom import zoom_to_animal
            bf = D.best_frame(run)
            if bf is None or bf["raw"] is None:
                return
            img = cv2.imread(str(bf["raw"]))
            if img is None:
                return
            crop, info = zoom_to_animal(img, [r for r in run.pose if r["frame_index"] == bf["frame_index"]])
            h, w = crop.shape[:2]
            k = 640 / max(h, w)
            if k < 1:
                crop = cv2.resize(crop, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                return
            m = D.measures(run)
            d = self.store.base / self.animal_id
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / f".incoming-photo-{id(buf) & 0xffff:x}.jpg"
            tmp.write_bytes(buf.tobytes())
            import os
            os.replace(tmp, d / "photo.jpg")
            A._atomic_write(d / "photo.json", {"schema": "hamstersense.animal_photo/1", "created": A._now(), "frames": m["frames"], "frames_with_any": m["raw"]["frames_with_any"],
                                              "zoom": info, "source": "automated_crop", "demo": bool(self.app.demo_run)})
        except Exception as ex:  # noqa: BLE001 - a missing photo must never break the results
            self.app.last_error = ex


class A_Disc:
    """Small adapter: the existing Disclosure with fixed children."""

    def __new__(cls, app, ic, children):
        from hamstersense.app import Disclosure
        d = Disclosure(app.w, "", ic)
        d.set_children(children)
        return d
