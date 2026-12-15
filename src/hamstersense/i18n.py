"""Interface strings (English / Italian) and language selection for the consumer app.

Only the *interface* is translated. Scientific field names in exports, the CSV/JSON schema, model names and the contents of the technical
details (library logs, provenance JSON) stay in English on purpose: they are data, and translating them would change what was recorded.
The wording of the four measures and of the limitations is kept deliberately close between the two languages.
"""

from __future__ import annotations

import html
import re
from typing import Callable

LANGS = ("en", "it")

# key -> (English, Italian). Keys with {placeholders} are filled by ``tr``.
_S: dict[str, tuple[str, str]] = {
    # ---- chrome
    "app_name": ("HamsterSense", "HamsterSense"),
    "tagline": ("Follow your hamster’s body landmarks in a short video.", "Segui i punti del corpo del tuo criceto in un breve video."),
    "badge_research": ("Research prototype · not a health check", "Prototipo di ricerca · non è un controllo sanitario"),
    "lang_label": ("Language", "Lingua"),
    "gpu_ready": ("GPU ready", "GPU pronta"),
    "gpu_missing": ("No GPU: analysis will be slow", "Nessuna GPU: l’analisi sarà lenta"),
    "gpu_missing_hint": ("Runtime ▸ Change runtime type ▸ GPU", "Runtime ▸ Cambia tipo di runtime ▸ GPU"),
    # ---- upload screen
    "up_title": ("Analyse a video", "Analizza un video"),
    "up_before": ("Before you start", "Prima di iniziare"),
    "view_label": ("How was it filmed?", "Com’è stato ripreso?"),
    "view_placeholder": ("Choose…", "Scegli…"),
    "view_top_down_fixed": ('Fixed, from above', 'Fissa, dall’alto'),
    "view_side_fixed": ('Fixed, side view', 'Fissa, di lato'),
    "view_handheld": ('Hand-held/moving', 'In mano/mobile'),
    "view_unknown": ('Not sure', 'Non so'),
    "view_hint": ('Fixed, from above = a fixed camera looking straight down. Only then are points marked valid. We never guess this.', 'Fissa, dall’alto = telecamera fissa che guarda dritto in basso. Solo allora i punti possono essere validi. Non lo indoviniamo mai.'),
    "auth_label": ("Model licence", "Licenza del modello"),
    "auth_placeholder": ('Choose…', 'Scegli…'),
    "auth_academic": ('Academic use', 'Uso accademico'),
    "auth_permission": ('Written consent', 'Consenso scritto'),
    "auth_hint": ('Academic use = academic, non-commercial research. Written consent = permission from the model’s licensors. The weights have their own licence ({card}); private or hobby use is not automatically covered. Recorded, not verified.', 'Uso accademico = ricerca accademica non commerciale. Consenso scritto = permesso dei titolari del modello. I pesi hanno una licenza propria ({card}); l’uso privato o per hobby non è coperto automaticamente. Registrato, non verificato.'),
    "model_card": ("model card", "scheda del modello"),
    "privacy_check": ("I may upload this video. It is processed on Google’s Colab servers and is not sent anywhere else.",
                      "Posso caricare questo video. Viene elaborato sui server Google di Colab e non è inviato altrove."),
    "choose_video": ("Choose a video", "Scegli un video"),
    "drop_title": ("Pick a video from your phone or computer", "Scegli un video dal telefono o dal computer"),
    "drop_sub": ("MP4 or MOV · 10–30 seconds is plenty · processing starts by itself", "MP4 o MOV · bastano 10–30 secondi · l’analisi parte da sola"),
    "todo_prefix": ("To continue:", "Per continuare:"),
    "todo_view": ("say how it was filmed", "indica come è stato ripreso"),
    "todo_auth": ("choose the model licence", "scegli la licenza del modello"),
    "todo_privacy": ("tick the upload confirmation", "spunta la conferma di caricamento"),
    "ready": ("Ready. Choose your video.", "Pronto. Scegli il tuo video."),
    "other_ways": ("Other ways to add a video", "Altri modi per aggiungere un video"),
    "other_ways_hint": ("If the main button does nothing, try one of these.", "Se il pulsante principale non fa nulla, prova uno di questi."),
    "path_label": ("Path of a file already in this runtime", "Percorso di un file già presente in questo runtime"),
    "path_use": ("Use this file", "Usa questo file"),
    "advanced": ("Advanced settings", "Impostazioni avanzate"),
    "adv_intro": ("Defaults are sensible. Model: DeepLabCut SuperAnimal-TopViewMouse (fixed). The accept threshold is written into the exports; the chart threshold only changes charts.",
                  "I valori predefiniti vanno bene. Modello: DeepLabCut SuperAnimal-TopViewMouse (fisso). La soglia di accettazione è scritta nelle esportazioni; quella dei grafici cambia solo i grafici."),
    "adv_session": ("Session name", "Nome sessione"),
    "adv_conf": ("Accept threshold", "Soglia di accettazione"),
    "adv_view": ("Chart threshold", "Soglia grafici"),
    "adv_n": ("Check frames", "Fotogrammi di controllo"),
    "adv_seed": ("Random seed", "Seme casuale"),
    "adv_review": ("Review frames", "Fotogrammi da rivedere"),
    "adv_zip_video": ("Include my original video in the ZIP", "Includi il mio video originale nello ZIP"),
    "adv_expert": ("Accuracy evaluation with your own annotations: expert notebook", "Valutazione dell’accuratezza con le tue annotazioni: notebook per esperti"),
    "demo_title": ("Just want to see how it works?", "Vuoi solo vedere come funziona?"),
    "demo_body": ("The demo uses a made-up clip and a stand-in model. It is not your video and not a real analysis.",
                  "La demo usa un clip inventato e un modello fittizio. Non è il tuo video e non è un’analisi reale."),
    "demo_btn": ("Run the demo", "Avvia la demo"),
    "demo_banner": ("DEMO · made-up clip, stand-in model. Not an analysis of your video.", "DEMO · clip inventato, modello fittizio. Non è un’analisi del tuo video."),
    "native_waiting": ("Waiting for your file… use the Colab file chooser that appears below.", "In attesa del file… usa il selettore file di Colab che compare sotto."),
    "native_none": ("No video was selected. Choose a video to continue.", "Nessun video selezionato. Scegli un video per continuare."),
    "native_failed": ("Colab’s file chooser could not be used. Open “Other ways to add a video” and try the standard picker or a file path.",
                      "Impossibile usare il selettore file di Colab. Apri “Altri modi per aggiungere un video” e prova il selettore standard o un percorso."),
    "client_selected": ("Selected: {name} ({size}). Sending it to the Colab runtime; on a phone this can take a minute or more. Keep this screen open.",
                        "Selezionato: {name} ({size}). Invio al runtime di Colab; da telefono può richiedere un minuto o più. Tieni aperta questa schermata."),
    "client_slow": ("Still sending {name} ({size}). Large videos can take several minutes. If nothing changes after about 5 minutes, try a shorter clip.",
                    "Invio di {name} ({size}) ancora in corso. I video grandi richiedono diversi minuti. Se dopo circa 5 minuti non cambia nulla, prova un clip più breve."),
    "busy_wait": ("Still working on the previous video. Please wait.", "Sto ancora elaborando il video precedente. Attendi."),
    "empty_file": ("The file “{name}” arrived empty (0 bytes). Please choose it again or try another way to add it.",
                   "Il file “{name}” è arrivato vuoto (0 byte). Sceglilo di nuovo o prova un altro modo per aggiungerlo."),
    "no_file_at": ("No file was found at “{path}”. Check the path or choose a video with the main button.",
                   "Nessun file trovato in “{path}”. Controlla il percorso o scegli un video con il pulsante principale."),
    # ---- processing screen
    "pr_title": ("Analysing your video", "Analisi del video in corso"),
    "pr_file": ("Video", "Video"),
    "pr_demo_file": ("Demo clip (made up)", "Clip dimostrativo (inventato)"),
    "pr_stage_count": ("Step {i} of {n}", "Passo {i} di {n}"),
    "st_prepare": ("Preparing your video", "Preparazione del video"),
    "st_quality": ("Checking every frame", "Controllo di ogni fotogramma"),
    "st_landmarks": ("Finding landmarks", "Ricerca dei punti del corpo"),
    "st_save": ("Saving results and drawing the video", "Salvataggio e disegno del video annotato"),
    "st_zip": ("Packing your results", "Preparazione dei risultati"),
    "st_landmarks_note": ("This is the slowest step. Keep this tab open.", "È il passo più lento. Tieni aperta questa scheda."),
    "pr_note": ("The video stays on Google’s Colab runtime. No time estimate is shown because the model does not report its own progress.",
                "Il video resta sul runtime di Colab. Non viene mostrata una stima del tempo perché il modello non comunica il proprio avanzamento."),
    "st_done_word": ("done", "fatto"),
    "st_now_word": ("in progress", "in corso"),
    "st_next_word": ("waiting", "in attesa"),
    # ---- results screen
    "rs_title": ("Results", "Risultati"),
    "rs_ready": ("Analysis finished", "Analisi completata"),
    "rs_frame_title": ("Representative frame", "Fotogramma rappresentativo"),
    "rs_frame_caption": ("Frame {i}{t}: {n} landmarks returned by the model, {h} at or above the threshold.", "Fotogramma {i}{t}: {n} punti restituiti dal modello, {h} pari o sopra la soglia."),
    "rs_frame_legend": ("Filled blue: returned, not valid (exploratory) · hollow red: below threshold · filled green: valid",
                        "Blu pieno: restituito, non valido (esplorativo) · rosso vuoto: sotto soglia · verde pieno: valido"),
    "rs_frame_none": ("The model returned no landmark in any eligible frame, so there is no frame to show.",
                      "Il modello non ha restituito alcun punto in nessun fotogramma idoneo: non c’è un fotogramma da mostrare."),
    "rs_frame_failed": ("The representative frame could not be shown here. It is in the ZIP.", "Impossibile mostrare qui il fotogramma rappresentativo. È nello ZIP."),
    "t_raw": ("Raw detection", "Rilevamento grezzo"),
    "t_raw_sub": ("of frames have a landmark", "dei fotogrammi ha un punto"),
    "t_thr": ("Above threshold {thr}", "Sopra la soglia {thr}"),
    "t_thr_sub": ("of frames", "dei fotogrammi"),
    "t_thr_sub_exp": ("of frames · exploratory", "dei fotogrammi · esplorativo"),
    "t_view": ("Supported view", "Vista supportata"),
    "t_view_yes": ("Yes", "Sì"),
    "t_view_no": ("No", "No"),
    "t_view_sub": ("you chose: {v}", "hai scelto: {v}"),
    "t_acc": ("Validated accuracy", "Accuratezza validata"),
    "t_acc_val": ("Not evaluated", "Non valutata"),
    "t_acc_sub": ("needs your own reference annotations", "servono annotazioni di riferimento"),
    "rs_cap_supported": ("The model returned landmarks in {r} of {n} frames; {v} count as valid (supported view, confidence at least {thr}).",
                         "Il modello ha restituito punti in {r} fotogrammi su {n}; {v} contano come validi (vista supportata, confidenza almeno {thr})."),
    "rs_cap_unsupported": ("The model returned landmarks in {r} of {n} frames. They are shown for exploration only and are not marked valid, because the camera view you chose is not a supported one. This is about the setup, not low confidence.",
                           "Il modello ha restituito punti in {r} fotogrammi su {n}. Sono mostrati solo a scopo esplorativo e non sono validi, perché la vista scelta non è supportata. Riguarda la ripresa, non una bassa confidenza."),
    "rs_cap_noaccept": ("The model returned predictions in {r} of {n} frames, but none reached the confidence threshold ({thr}).",
                        "Il modello ha restituito previsioni in {r} fotogrammi su {n}, ma nessuna ha raggiunto la soglia di confidenza ({thr})."),
    "rs_cap_zero": ("The model did not find the animal in any frame. That is a valid result, not a failure of your upload.",
                    "Il modello non ha trovato l’animale in nessun fotogramma. È un risultato valido, non un errore del caricamento."),
    "rs_not_accuracy": ("These numbers describe what the model returned, not whether the points are in the right place. Nothing here is a health assessment.",
                        "Questi numeri descrivono ciò che il modello ha restituito, non se i punti sono nel posto giusto. Nulla qui è una valutazione sanitaria."),
    "rs_exploratory": ("Exploratory only: raw model output, not valid measurements, nothing validated.", "Solo esplorativo: output grezzo del modello, non misure valide, nulla di validato."),
    "rs_converted": ("Your video was turned upright and converted; coordinates refer to the converted frame (mapping back is in the ZIP).",
                     "Il video è stato raddrizzato e convertito; le coordinate si riferiscono al fotogramma convertito (la corrispondenza è nello ZIP)."),
    "rs_timing": ("Analysed in {s} s on {hw} ({fps} frames/s during inference).", "Analizzato in {s} s su {hw} ({fps} fotogrammi/s durante l’inferenza)."),
    "rs_no_gpu": ("no GPU", "nessuna GPU"),
    "vid_title": ("Annotated video", "Video annotato"),
    "vid_legend": ("Drawn from the model’s raw output. Frames reserved for independent evaluation are shown without predictions.",
                   "Disegnato dall’output grezzo del modello. I fotogrammi riservati alla valutazione indipendente sono senza previsioni."),
    "vid_orig": ("Original video", "Video originale"),
    "vid_big": ("{label}: {mb} MB is too large to play here. Use the download button.", "{label}: {mb} MB sono troppi per la riproduzione qui. Usa il pulsante di download."),
    "vid_missing": ("{label} is not available.", "{label} non disponibile."),
    "act_report": ("View report", "Vedi il report"),
    "act_zip": ("Download results (ZIP)", "Scarica i risultati (ZIP)"),
    "act_zip_again": ("Create the ZIP again", "Crea di nuovo lo ZIP"),
    "act_new": ("New analysis", "Nuova analisi"),
    "act_retry": ("Redraw results", "Ridisegna i risultati"),
    "act_back": ("Back to results", "Torna ai risultati"),
    "act_report_file": ("Download full report (HTML)", "Scarica il report completo (HTML)"),
    "act_annotated": ("Download annotated video (MP4)", "Scarica il video annotato (MP4)"),
    "act_original": ("Download analysed video (MP4)", "Scarica il video analizzato (MP4)"),
    "more_downloads": ("More downloads", "Altri download"),
    "saved_ok": ("Saved automatically: {name} ({mb} MB).", "Salvato automaticamente: {name} ({mb} MB)."),
    "saved_minimal": ("Saved automatically as a minimal ZIP ({name}, {mb} MB): the full one could not be built, but all analysis files are inside.",
                      "Salvato automaticamente come ZIP minimo ({name}, {mb} MB): quello completo non si è potuto creare, ma i file dell’analisi ci sono tutti."),
    "saved_failed": ("The ZIP could not be created, but your analysis files are still on this runtime. Press “Create the ZIP again”.",
                     "Impossibile creare lo ZIP, ma i file dell’analisi sono ancora su questo runtime. Premi “Crea di nuovo lo ZIP”."),
    "render_partial": ("Some parts of this page could not be drawn. Your data is safe: it was saved before drawing started. Use “Redraw results”.",
                       "Alcune parti di questa pagina non si sono potute disegnare. I dati sono al sicuro: sono stati salvati prima del disegno. Usa “Ridisegna i risultati”."),
    "dl_started": ("Download started: {name} ({mb} MB). If nothing happens, find it in the Files panel.", "Download avviato: {name} ({mb} MB). Se non succede nulla, trovalo nel pannello File."),
    "dl_saved_only": ("Saved: {name} ({mb} MB). Direct download is only available inside Colab; find the file in the Files panel.",
                      "Salvato: {name} ({mb} MB). Il download diretto è disponibile solo in Colab; trova il file nel pannello File."),
    "dl_failed": ("{why} Your analysis files and any earlier ZIP are not affected.", "{why} I file dell’analisi e l’eventuale ZIP precedente non sono interessati."),
    "sec_charts": ("Detailed charts", "Grafici dettagliati"),
    "sec_review": ("Review frames", "Fotogrammi da rivedere"),
    "sec_tech": ("Technical details", "Dettagli tecnici"),
    "sec_science": ("Scientific status and limits", "Stato scientifico e limiti"),
    "sec_failed": ("“{name}” could not be drawn. Your analysis is safe and saved; press “Redraw results” to try again.",
                   "Impossibile disegnare “{name}”. L’analisi è al sicuro e salvata; premi “Ridisegna i risultati” per riprovare."),
    "sec_big": ("this part would be {mb} MB; the limit is {lim} MB", "questa parte sarebbe di {mb} MB; il limite è {lim} MB"),
    "chart_cov": ("Coverage per landmark", "Copertura per punto"),
    "chart_cov_note": ("Dark bar: share of frames where the model returned the landmark. Light bar: share at or above the threshold. Neither is accuracy.",
                       "Barra scura: quota di fotogrammi in cui il modello ha restituito il punto. Barra chiara: quota pari o sopra la soglia. Nessuna è accuratezza."),
    "chart_conf": ("Raw model confidence over time", "Confidenza grezza del modello nel tempo"),
    "chart_conf_note": ("Gaps are real gaps: no value from the model means unknown, not zero. The dashed line is the pipeline threshold. Confidence is a raw score, not a probability.",
                        "Gli spazi vuoti sono reali: nessun valore dal modello significa sconosciuto, non zero. La linea tratteggiata è la soglia della pipeline. La confidenza è un punteggio grezzo, non una probabilità."),
    "chart_none": ("No data to chart.", "Nessun dato da mostrare."),
    "chart_seconds": ("seconds", "secondi"),
    "review_note": ("Selected with the help of model output, so biased by design. Never part of the independent sample.",
                    "Scelti con l’aiuto dell’output del modello, quindi parziali per costruzione. Mai parte del campione indipendente."),
    "review_none": ("No review frames were written.", "Nessun fotogramma da rivedere è stato scritto."),
    "tech_files": ("Files are stored on the Colab runtime in: {path}", "I file sono sul runtime di Colab in: {path}"),
    "tech_note_en": ("Technical details are shown in English.", "I dettagli tecnici sono mostrati in inglese."),
    "sci_status": ("Independent validation: {s}", "Validazione indipendente: {s}"),
    "sci_not_eval": ("NOT EVALUATED", "NON VALUTATA"),
    "sci_body": ("Accuracy can only be measured against independent manual reference annotations of a predeclared sample of frames. None were evaluated here, so no accuracy is claimed.",
                 "L’accuratezza si può misurare solo con annotazioni manuali indipendenti su un campione di fotogrammi dichiarato in anticipo. Qui non ne è stata valutata nessuna: non si dichiara alcuna accuratezza."),
    "lim_1": ("Research prototype; not a diagnostic or veterinary tool.", "Prototipo di ricerca; non è uno strumento diagnostico o veterinario."),
    "lim_2": ("No health, pain, activity or normality inference is produced. Missing or hidden data are unknown, not inactivity.",
              "Non viene prodotta alcuna inferenza su salute, dolore, attività o normalità. I dati mancanti o nascosti sono sconosciuti, non inattività."),
    "lim_3": ("Confidence values are raw model scores, not calibrated probabilities.", "I valori di confidenza sono punteggi grezzi del modello, non probabilità calibrate."),
    "lim_4": ("Coordinates are in pixels; there are no physical units without calibration.", "Le coordinate sono in pixel; senza calibrazione non ci sono unità fisiche."),
    "lim_5": ("Other quality checks (camera movement, occlusion, animal out of frame) are not implemented and are unknown, not passed.",
              "Gli altri controlli di qualità (movimento della telecamera, occlusione, animale fuori campo) non sono implementati: sono sconosciuti, non superati."),
    "lim_6": ("Transfer of a mouse-trained model to dwarf hamsters is unvalidated.", "L’applicabilità di un modello addestrato sui topi ai criceti nani non è validata."),
    "footer": ("Code: Apache-2.0 · model weights: separate licence · research prototype.", "Codice: Apache-2.0 · pesi del modello: licenza separata · prototipo di ricerca."),
    # ---- report view
    "rp_title": ("Report", "Report"),
    "rp_intro": ("A readable summary of this analysis. The full interactive report and all data are in the downloads.",
                 "Un riepilogo leggibile di questa analisi. Il report interattivo completo e tutti i dati sono nei download."),
    "rp_video": ("Video", "Video"),
    "rp_measures": ("The four measures, kept separate", "Le quattro misure, tenute separate"),
    "rp_m1": ("How often the model returned a coordinate at all, regardless of confidence and camera view.", "Quanto spesso il modello ha restituito una coordinata, a prescindere da confidenza e vista."),
    "rp_m2": ("How many returned points have a raw confidence at or above the threshold ({thr}). The threshold is never lowered.", "Quanti punti restituiti hanno una confidenza grezza pari o sopra la soglia ({thr}). La soglia non viene mai abbassata."),
    "rp_m3": ("Whether the chosen setup allows points to be marked valid (v0.1: fixed camera looking straight down).", "Se la ripresa scelta consente di marcare i punti come validi (v0.1: telecamera fissa dall’alto)."),
    "rp_m4": ("Needs independent manual reference annotations. None were evaluated.", "Servono annotazioni manuali di riferimento indipendenti. Nessuna è stata valutata."),
    "rp_valid": ("Valid points", "Punti validi"),
    "rp_valid_val": ("{c} points in {f} frames", "{c} punti in {f} fotogrammi"),
    "rp_valid_zero_view": ("0 because the view is not supported, not because of low confidence.", "0 perché la vista non è supportata, non per bassa confidenza."),
    "rp_how": ("How it was made", "Come è stato fatto"),
    "rp_model": ("Model", "Modello"),
    "rp_revision": ("Model revision", "Revisione del modello"),
    "rp_weights": ("Weights licence declared by you (unverified)", "Licenza dei pesi dichiarata da te (non verificata)"),
    "rp_code": ("Code version", "Versione del codice"),
    "rp_source": ("Video fingerprint (SHA-256)", "Impronta del video (SHA-256)"),
    "rp_size": ("Size", "Dimensione"),
    "rp_dur": ("Duration", "Durata"),
    "rp_frames": ("Frames", "Fotogrammi"),
    "rp_view": ("Camera view you declared", "Vista dichiarata da te"),
    "rp_threshold": ("Confidence threshold (pipeline)", "Soglia di confidenza (pipeline)"),
    "rp_no_calib": ("Coordinates are pixels. No calibration.", "Coordinate in pixel. Nessuna calibrazione."),
    "rp_limits": ("Limits", "Limiti"),
    "rp_failed": ("The report could not be drawn here. The ZIP and the downloads are not affected.", "Impossibile disegnare il report qui. Lo ZIP e i download non sono interessati."),
    # ---- errors
    "err_title": ("That didn’t work", "Qualcosa non ha funzionato"),
    "err_kept": ("Your finished analysis is safe (see Download results).", "L’analisi completata è al sicuro (vedi Scarica i risultati)."),
    "err_nothing": ("Nothing from this attempt was kept. You can choose another video.", "Di questo tentativo non è stato conservato nulla. Puoi scegliere un altro video."),
    "err_technical": ("Technical details", "Dettagli tecnici"),
    "err_generic": ("Something went wrong. Please run the launch cell again.", "Qualcosa è andato storto. Esegui di nuovo la cella di avvio."),
    "err_no_analysis": ("There is no finished analysis to redraw. Choose a video first.", "Non c’è un’analisi completata da ridisegnare. Scegli prima un video."),
    "err_need": ("Please {todo}.", "Per favore {todo}."),
}

# Shown in the UI for the camera views; the underlying values never change.
VIEW_KEYS = {"top_down_fixed": "view_top_down_fixed", "side_fixed": "view_side_fixed", "handheld": "view_handheld", "unknown": "view_unknown"}
AUTH_KEYS = {"academic-noncommercial": "auth_academic", "licensor-written-permission": "auth_permission"}


def tr(lang: str, key: str, **kw) -> str:
    """Translate (plain text, NOT escaped: callers escape or build HTML). Unknown language falls back to English; a missing key is a bug and raises."""
    en, it = _S[key]
    s = it if lang == "it" else en
    return s.format(**kw) if kw else s


def normalize_lang(code: str | None) -> str:
    """'it-IT', 'it_CH', 'IT' -> 'it'; anything not Italian -> 'en' (the default)."""
    m = re.match(r"\s*([A-Za-z]{2})", code or "")
    return "it" if m and m.group(1).lower() == "it" else "en"


def detect_language(detector: Callable[[], str | None] | None = None) -> tuple[str, str]:
    """Pick the interface language automatically. Returns (language, source).

    Inside Colab the browser's own language is read with ``google.colab.output.eval_js('navigator.language')``. A server-side notebook has no
    reliable way to know the browser language (environment variables describe the server, not the reader), so the default is English and the
    reader switches with the language buttons. ``detector`` is replaceable for tests.
    """
    try:
        if detector is not None:
            code = detector()
            return (normalize_lang(code), "detector") if code else ("en", "default")
        from google.colab import output  # type: ignore

        code = output.eval_js("navigator.language", timeout_sec=3)
        return (normalize_lang(code), "browser") if code else ("en", "default")
    except Exception:  # noqa: BLE001 - not in Colab or the call failed: English, switchable
        return "en", "default"


def e(x) -> str:
    return html.escape(str(x))
