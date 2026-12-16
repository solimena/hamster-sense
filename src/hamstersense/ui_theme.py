"""Presentation layer of the consumer app: design tokens, one stylesheet, line icons and small HTML builders.

Why this exists: native ipywidgets carry the host's (Colab / Jupyter) look and cannot be made to look like a product. So all *content* is plain
HTML/CSS owned by this module (cards, tiles, stages, banners, charts) and the few *controls* that must stay native (file chooser, dropdowns,
checkbox, buttons) are skinned by the same stylesheet. Every colour is explicit, so a light or a dark Colab theme around the app changes nothing
inside it. Nothing here executes code in the browser; it is HTML + CSS only.

Design tokens (the product design system):  background #F7F8F5 · cards #FFFFFF · primary #426B50 · secondary #DFEAE0 · text #25332B.
Warm colours (amber, red) are used only for statuses that mean something (an unsupported view, an error) and never as decoration.
"""

from __future__ import annotations

from urllib.parse import quote

from hamstersense.i18n import e

TOKENS = {"bg": "#F7F8F5", "card": "#FFFFFF", "primary": "#426B50", "secondary": "#DFEAE0", "text": "#25332B"}

# Consistent 24x24 line icons (stroke 1.8, round caps). Used inline in HTML and, through CSS masks, on native buttons (class ``hs-ic-<name>``).
ICONS = {
    "upload": "M12 16V4M7 9l5-5 5 5M4 16v3a1 1 0 001 1h14a1 1 0 001-1v-3",
    "download": "M12 4v12M7 11l5 5 5-5M4 20h16",
    "report": "M7 3h7l5 5v12a1 1 0 01-1 1H7a1 1 0 01-1-1V4a1 1 0 011-1zM14 3v5h5M9 13h6M9 17h6",
    "plus": "M12 5v14M5 12h14",
    "back": "M15 5l-7 7 7 7",
    "chevron": "M6 9l6 6 6-6",
    "play": "M8 5v14l11-7z",
    "refresh": "M20 11a8 8 0 10-2.3 5.7M20 5v6h-6",
    "info": "M12 3a9 9 0 100 18 9 9 0 000-18zM12 11v5M12 8v.01",
    "alert": "M12 4l9 16H3zM12 10v4M12 17v.01",
    "check": "M5 12.5l4.5 4.5L19 7.5",
    "shield": "M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z",
    "target": "M12 3a9 9 0 100 18 9 9 0 000-18zM12 8a4 4 0 100 8 4 4 0 000-8z",
    "sliders": "M4 7h9M17 7h3M4 17h3M11 17h9M15 5v4M9 15v4",
    "eye": "M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12zM12 9a3 3 0 100 6 3 3 0 000-6z",
    "flask": "M9 3h6M10 3v6l-5 9a2 2 0 001.8 3h10.4a2 2 0 001.8-3l-5-9V3M7.5 15h9",
    "film": "M4 6h12a1 1 0 011 1v10a1 1 0 01-1 1H4a1 1 0 01-1-1V7a1 1 0 011-1zM17 10l4-2v8l-4-2",
    "image": "M4 5h16v14H4zM4 16l5-5 4 4 3-3 4 4M9 9.5v.01",
    "chart": "M4 20V4M4 20h16M8 16l4-5 3 3 5-7",
    "terminal": "M4 5h16v14H4zM8 10l3 2-3 2M13 15h4",
    "paw": "M12 5a7 7 0 100 14 7 7 0 000-14zM6.6 8.6a2.3 2.3 0 11-1-3.1M17.4 8.6a2.3 2.3 0 101-3.1M9.5 11v.01M14.5 11v.01M10.3 14.6q1.7 1.1 3.4 0",
    "folder": "M3 7a1 1 0 011-1h5l2 2h8a1 1 0 011 1v9a1 1 0 01-1 1H4a1 1 0 01-1-1z",
    "trash": "M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v6M14 11v6",
    "clock": "M12 3a9 9 0 100 18 9 9 0 000-18zM12 7v5l3 2",
    "cloud": "M7 18a4 4 0 01-.5-8 5.5 5.5 0 0110.6 1.5A3.3 3.3 0 0117 18z",
    "cpu": "M8 8h8v8H8zM4 10h2M4 14h2M18 10h2M18 14h2M10 4v2M14 4v2M10 18v2M14 18v2",
}


def icon(name: str, size: int = 20, cls: str = "") -> str:
    """Inline SVG line icon (decorative: aria-hidden)."""
    return (f'<svg class="hs-i {cls}" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" '
            f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="{ICONS[name]}"/></svg>')


def _mask_css() -> str:
    out = []
    for n, d in ICONS.items():
        svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' "
               f"stroke-linejoin='round'><path d='{d}'/></svg>")
        uri = "url(\"data:image/svg+xml," + quote(svg, safe="/:=' ") + "\")"
        out.append(f".hs-app .hs-ic-{n}::before{{-webkit-mask-image:{uri};mask-image:{uri}}}")
    return "\n".join(out)


_BASE = """
.hs-app{--bg:#F7F8F5;--card:#FFFFFF;--pri:#426B50;--pri-d:#335540;--sec:#DFEAE0;--txt:#25332B;--mut:#52625A;--bd:#DCE3DA;--bd2:#C9D4C8;
 --warn-bg:#FFF5DB;--warn-bd:#E2BE62;--warn-tx:#5F4200;--bad-bg:#FCEBE7;--bad-bd:#DFA498;--bad-tx:#7A2216;--focus:#1E5FB4;
 font-family:Inter,-apple-system,BlinkMacSystemFont,"SF Pro Text","Segoe UI",Roboto,system-ui,sans-serif;font-size:16px;line-height:1.45;color:var(--txt);
 background:var(--bg);border:1px solid var(--bd);border-radius:22px;padding:10px;width:100%;max-width:760px;margin:0 auto;box-sizing:border-box;overflow:visible;
 -webkit-text-size-adjust:100%}
.hs-app,.hs-app *{box-sizing:border-box}
.hs-app .widget-vbox,.hs-app .widget-hbox,.hs-app .widget-box{overflow:visible;min-width:0;max-width:100%}
.hs-app .widget-html,.hs-app .widget-html-content,.hs-app .widget-output,.hs-app .jp-OutputArea,.hs-app .jp-OutputArea-output{overflow:visible !important;height:auto !important;min-width:0;max-width:100%;
 padding:0 !important;margin:0 !important;line-height:inherit !important;font-size:inherit !important;color:var(--txt) !important;background:transparent !important}
.hs-app .widget-label,.hs-app label{color:var(--txt) !important;opacity:1 !important}
.hs-app h1,.hs-app h2,.hs-app h3,.hs-app p{margin:0;padding:0;color:var(--txt)}
.hs-sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap}
.hs-stack{display:flex;flex-direction:column;gap:10px}
.hs-card{background:var(--card);border:1px solid var(--bd);border-radius:18px;padding:12px;box-shadow:0 1px 2px rgba(37,51,43,.05)}
.hs-card>.widget-html:only-child{width:100%}
.hs-row{display:flex;flex-flow:row wrap;gap:10px;align-items:stretch}
.hs-row>*{flex:1 1 190px !important;min-width:0 !important;width:auto !important}
.hs-app .hs-bar-top{display:flex;flex-flow:row wrap;align-items:center;gap:8px;justify-content:space-between}
.hs-app .hs-bar-top>.hs-brandbox{flex:1 1 150px !important;min-width:0}
.hs-app .hs-langs{display:flex;flex-flow:row nowrap;gap:6px;flex:0 0 auto !important;width:auto !important}
.hs-brand{display:flex;align-items:center;gap:10px}
.hs-logo{width:40px;height:40px;border-radius:12px;background:var(--pri);color:#fff;display:flex;align-items:center;justify-content:center;flex:0 0 auto}
.hs-brandname{font-size:19px;font-weight:700;letter-spacing:-.2px}
.hs-h1{font-size:22px;font-weight:700;letter-spacing:-.3px;line-height:1.2}
.hs-h2{font-size:17px;font-weight:650;line-height:1.3}
.hs-h3{font-size:15px;font-weight:650;line-height:1.3;margin:12px 0 4px}
.hs-sub{color:var(--mut);font-size:15px;margin-top:4px}
.hs-muted{color:var(--mut);font-size:14px}.hs-small{font-size:13px;color:var(--mut)}
.hs-tag{display:flex;gap:8px;align-items:flex-start;color:var(--mut);font-size:13px;margin-top:8px}
.hs-tag svg{flex:0 0 auto;margin-top:1px}
.hs-chip{display:inline-flex;align-items:center;gap:6px;border-radius:999px;padding:3px 10px;font-size:13px;line-height:1.4;background:var(--sec);color:var(--txt);margin:0 6px 6px 0}
.hs-chip.warn{background:var(--warn-bg);color:var(--warn-tx);border:1px solid var(--warn-bd)}
.hs-chip.mute{background:#EEF1EC;color:var(--mut)}
.hs-banner{display:flex;gap:10px;align-items:flex-start;border-radius:14px;padding:10px 12px;font-size:14px;line-height:1.4;border:1px solid var(--bd2);background:var(--sec);color:var(--txt)}
.hs-banner svg{flex:0 0 auto;margin-top:1px}
.hs-banner>div{min-width:0;overflow-wrap:anywhere}
.hs-banner.warn{background:var(--warn-bg);border-color:var(--warn-bd);color:var(--warn-tx)}
.hs-banner.bad{background:var(--bad-bg);border-color:var(--bad-bd);color:var(--bad-tx)}
.hs-banner.info{background:#fff;border-color:var(--bd);color:var(--txt)}
.hs-banner b{font-weight:650}
.hs-demo{background:var(--warn-bg);border:1px solid var(--warn-bd);color:var(--warn-tx);border-radius:14px;padding:8px 12px;font-weight:600;font-size:14px}
.hs-field{display:flex;flex-direction:column;gap:4px}
.hs-flabel{font-size:14px;font-weight:600;color:var(--txt)}
.hs-drop{border:1.5px dashed var(--pri);border-radius:18px;background:#fff;padding:16px 12px;text-align:center;display:flex;flex-direction:column;gap:10px;align-items:stretch}
.hs-drop .hs-dropicon{width:48px;height:48px;border-radius:16px;background:var(--sec);color:var(--pri);display:flex;align-items:center;justify-content:center;margin:0 auto}
.hs-clientstatus{display:none;background:var(--sec);color:var(--txt);border:1px solid var(--bd2);border-radius:12px;padding:10px 12px;font-size:14px;overflow-wrap:anywhere}
/* ---- native controls, skinned */
.hs-app .jupyter-button,.hs-app button.jupyter-button{width:100% !important;min-width:0 !important;height:auto !important;min-height:48px;margin:0 !important;padding:10px 16px !important;
 display:flex !important;align-items:center;justify-content:center;gap:8px;white-space:normal !important;overflow:visible !important;text-overflow:clip !important;text-align:center;
 line-height:1.25 !important;font-family:inherit !important;font-size:16px !important;font-weight:600 !important;color:var(--txt) !important;background:#fff !important;
 border:1px solid var(--bd2) !important;border-radius:14px !important;box-shadow:none !important;opacity:1 !important;-webkit-appearance:none;appearance:none;cursor:pointer;
 -webkit-tap-highlight-color:transparent}
.hs-app .jupyter-button[style*="display: none"],.hs-app .widget-button[style*="display: none"]{display:none !important}
.hs-app .jupyter-button .fa,.hs-app .jupyter-button i{display:none !important}
.hs-app .jupyter-button:hover:not(:disabled){background:#F1F5F0 !important}
.hs-app .jupyter-button:active:not(:disabled){background:var(--sec) !important}
.hs-app .jupyter-button:focus-visible,.hs-app select:focus-visible,.hs-app input:focus-visible,.hs-app .jupyter-button:focus{outline:3px solid var(--focus) !important;outline-offset:2px !important}
.hs-app .jupyter-button[class*="hs-ic-"]::before,.hs-app .hs-ic::before{content:"";width:20px;height:20px;flex:0 0 auto;background:currentColor;-webkit-mask-repeat:no-repeat;mask-repeat:no-repeat;
 -webkit-mask-position:center;mask-position:center;-webkit-mask-size:contain;mask-size:contain}
.hs-app .jupyter-button.hs-fileup{font-size:0 !important}
.hs-app .jupyter-button.hs-fileup::after{content:attr(title);font-size:16px;font-weight:600;line-height:1.25}
.hs-app .jupyter-button.hs-primary{background:var(--pri) !important;color:#fff !important;border-color:var(--pri) !important}
.hs-app .jupyter-button.hs-primary:hover:not(:disabled){background:var(--pri-d) !important}
.hs-app .jupyter-button.hs-secondary{background:var(--sec) !important;color:var(--txt) !important;border-color:var(--sec) !important}
.hs-app .jupyter-button.hs-secondary:hover:not(:disabled){background:#CFE0D1 !important}
.hs-app .jupyter-button.hs-ghost{background:#fff !important;color:var(--txt) !important}
.hs-app .jupyter-button.hs-lang{min-height:44px;min-width:48px !important;width:auto !important;padding:6px 10px !important;font-size:14px !important;border-radius:12px !important}
.hs-app .jupyter-button.hs-lang.hs-on{background:var(--pri) !important;color:#fff !important;border-color:var(--pri) !important}
.hs-app .jupyter-button.hs-disc{justify-content:flex-start;text-align:left;background:#fff !important;border-color:var(--bd) !important;border-radius:16px !important;padding:12px 14px !important}
.hs-app .jupyter-button.hs-disc::after{content:"";margin-left:auto;width:20px;height:20px;flex:0 0 auto;background:currentColor;-webkit-mask:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M6 9l6 6 6-6'/%3E%3C/svg%3E") center/contain no-repeat;
 mask:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M6 9l6 6 6-6'/%3E%3C/svg%3E") center/contain no-repeat;transition:transform .15s}
.hs-app .jupyter-button.hs-disc.hs-open::after{transform:rotate(180deg)}
.hs-app .jupyter-button.hs-disc.hs-open{background:var(--sec) !important;border-color:var(--sec) !important}
.hs-app .jupyter-button:disabled,.hs-app .jupyter-button.mod-disabled{background:#E8ECE6 !important;color:#52625A !important;border-color:#D5DDD3 !important;cursor:not-allowed}
.hs-app .jupyter-button.hs-primary:disabled{background:#C9D3CA !important;color:#2F3D35 !important;border-color:#C9D3CA !important}
.hs-app select,.hs-app .widget-dropdown select{width:100% !important;min-height:48px;height:auto !important;font-family:inherit;font-size:16px !important;color:var(--txt) !important;background-color:#fff !important;
 border:1px solid var(--bd2) !important;border-radius:12px !important;padding:8px 32px 8px 10px !important;opacity:1 !important;-webkit-appearance:none;appearance:none;
 background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%2325332B' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M6 9l6 6 6-6'/%3E%3C/svg%3E") !important;
 background-repeat:no-repeat !important;background-position:right 9px center !important;background-size:18px !important;text-overflow:ellipsis}
.hs-app select:disabled,.hs-app input:disabled{background-color:#E8ECE6 !important;color:#52625A !important}
.hs-app input[type=text],.hs-app .widget-text input,.hs-app .widget-inttext input,.hs-app .widget-floattext input{width:100% !important;min-height:48px;font-family:inherit;font-size:16px !important;
 color:var(--txt) !important;background:#fff !important;border:1px solid var(--bd2) !important;border-radius:12px !important;padding:8px 12px !important}
.hs-app .widget-dropdown,.hs-app .widget-text,.hs-app .widget-inttext,.hs-app .widget-floattext,.hs-app .widget-hslider,.hs-app .widget-checkbox{width:100% !important;max-width:100%;height:auto !important;min-height:0;margin:0 !important}
.hs-app .widget-dropdown>label.widget-label,.hs-app .widget-text>label.widget-label,.hs-app .widget-inttext>label.widget-label,.hs-app .widget-floattext>label.widget-label,.hs-app .widget-hslider>label.widget-label{
 flex:1 0 100% !important;width:100% !important;text-align:left !important;padding:0 0 4px 0 !important;font-size:14px;font-weight:600}
.hs-app .widget-dropdown,.hs-app .widget-text,.hs-app .widget-inttext,.hs-app .widget-floattext,.hs-app .widget-hslider{flex-wrap:wrap !important}
.hs-app .widget-checkbox{display:flex !important}
.hs-app .widget-checkbox>label.widget-label{display:none !important}
.hs-app .widget-checkbox label.widget-label-basic,.hs-app .widget-checkbox label:not(.widget-label){display:flex !important;align-items:flex-start;gap:12px;width:100%;min-height:48px;padding:6px 2px;
 white-space:normal !important;height:auto !important;line-height:1.4;font-size:15px;cursor:pointer}
.hs-app .widget-checkbox input[type=checkbox],.hs-app input[type=checkbox]{width:26px !important;height:26px !important;min-height:26px !important;flex:0 0 26px;margin:1px 0 0 0 !important;accent-color:var(--pri)}
.hs-app .widget-hslider .slider-container{min-width:0;flex:1 1 100%}
.hs-app a{color:var(--pri);text-decoration:underline;overflow-wrap:anywhere}
/* ---- tiles, stages, progress */
.hs-tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(100px,1fr));gap:8px}
.hs-tile{background:#fff;border:1px solid var(--bd);border-radius:14px;padding:10px;display:flex;flex-direction:column;gap:2px;min-width:0}
.hs-tile .hs-tl{display:flex;gap:6px;align-items:flex-start;font-size:12.5px;font-weight:600;color:var(--mut);line-height:1.25}
.hs-tile .hs-tl svg{flex:0 0 auto;color:var(--pri)}
.hs-tile .hs-tv{font-size:26px;font-weight:700;letter-spacing:-.5px;line-height:1.15;color:var(--txt);overflow-wrap:anywhere}
.hs-tile .hs-tv.sm{font-size:18px;letter-spacing:0}
.hs-tile .hs-ts{font-size:12.5px;color:var(--mut);line-height:1.3;overflow-wrap:anywhere}
.hs-tile.warn{background:var(--warn-bg);border-color:var(--warn-bd)}.hs-tile.warn .hs-tv,.hs-tile.warn .hs-tl,.hs-tile.warn .hs-ts{color:var(--warn-tx)}
.hs-tile.mute{background:#F2F4F1}
.hs-stages{list-style:none;margin:10px 0 0;padding:0;display:flex;flex-direction:column;gap:2px}
.hs-stages li{display:flex;gap:12px;align-items:flex-start;padding:8px 2px;color:var(--mut);font-size:15px;line-height:1.35}
.hs-stages li .hs-dot{flex:0 0 26px;width:26px;height:26px;border-radius:50%;border:2px solid var(--bd2);display:flex;align-items:center;justify-content:center;background:#fff;color:#fff}
.hs-stages li.done{color:var(--txt)}.hs-stages li.done .hs-dot{background:var(--pri);border-color:var(--pri)}
.hs-stages li.now{color:var(--txt);font-weight:650}.hs-stages li.now .hs-dot{border-color:var(--pri);border-top-color:transparent;animation:hs-spin 1s linear infinite}
.hs-stages li .hs-st{min-width:0;overflow-wrap:anywhere}.hs-stages li .hs-sn{display:block;font-weight:400;font-size:13px;color:var(--mut)}
.hs-ind{height:8px;border-radius:999px;background:var(--sec);overflow:hidden;position:relative;margin:12px 0 4px}
.hs-ind::after{content:"";position:absolute;top:0;bottom:0;left:-40%;width:40%;background:var(--pri);border-radius:999px;animation:hs-slide 1.5s ease-in-out infinite}
@keyframes hs-slide{0%{left:-40%}100%{left:100%}}@keyframes hs-spin{to{transform:rotate(360deg)}}
@media (prefers-reduced-motion:reduce){.hs-ind::after{animation:none;left:0;width:100%;opacity:.5}.hs-stages li.now .hs-dot{animation:none}}
.hs-entry{min-width:0}.hs-entry svg{vertical-align:-3px;color:var(--pri)}
.hs-file{display:flex;gap:10px;align-items:flex-start;background:var(--sec);border-radius:14px;padding:10px 12px}
.hs-file svg{flex:0 0 auto;color:var(--pri);margin-top:2px}.hs-file .hs-fn{font-weight:650;overflow-wrap:anywhere;min-width:0}
/* ---- media + charts + report */
.hs-media img,.hs-media video{display:block;max-width:100%;max-height:560px;width:auto;height:auto;margin:0 auto;border-radius:12px;background:#0E1511}
.hs-cap{font-size:13px;color:var(--mut);margin-top:8px;line-height:1.4}
.hs-kv{display:grid;grid-template-columns:minmax(0,1fr);gap:0;margin:6px 0}
.hs-kv>div{padding:8px 0;border-bottom:1px solid var(--bd);min-width:0}.hs-kv>div:last-child{border-bottom:0}
.hs-kv .k{display:block;font-size:12.5px;color:var(--mut)}
.hs-kv.strong .k{font-size:15px;font-weight:650;color:var(--txt)}.hs-kv.strong .v{font-size:14px;color:var(--mut)}.hs-kv .v{display:block;font-size:15px;overflow-wrap:anywhere}
.hs-bars .row{margin:8px 0}.hs-bars .nm{font-size:13px;overflow-wrap:anywhere;margin-bottom:2px}
.hs-bars .tr{height:10px;background:#EAEFE9;border-radius:99px;position:relative;overflow:hidden}
.hs-bars .b1{position:absolute;left:0;top:0;bottom:0;background:var(--pri);border-radius:99px}
.hs-bars .b2{position:absolute;left:0;top:0;bottom:0;background:#9DBBA6;border-radius:99px}
.hs-bars .vals{font-size:12px;color:var(--mut);margin-top:2px}
.hs-svg{width:100%;height:auto;display:block}
.hs-legend{display:flex;flex-flow:row wrap;gap:6px 12px;font-size:12.5px;color:var(--mut);margin-top:6px}
.hs-legend i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:5px;vertical-align:-1px}
.hs-list{margin:6px 0 0;padding-left:20px}.hs-list li{margin:4px 0;font-size:14px;overflow-wrap:anywhere}
.hs-app pre{white-space:pre-wrap;word-break:break-word;overflow:visible;background:#F2F4F1;color:var(--txt);border-radius:12px;padding:10px;font-size:12px;line-height:1.4;margin:6px 0}
.hs-app img.rf{max-width:100%;height:auto;border:1px solid var(--bd);border-radius:12px}
.hs-app .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(100px,1fr));gap:8px}
.hs-app .note,.hs-app .warn,.hs-app .bad{border-radius:12px;padding:8px 12px;font-size:13px;margin:6px 0}
.hs-app .note{background:var(--sec)}.hs-app .warn{background:var(--warn-bg);color:var(--warn-tx)}.hs-app .bad{background:var(--bad-bg);color:var(--bad-tx)}
.hs-app code{background:#EEF1EC;padding:0 4px;border-radius:4px;overflow-wrap:anywhere}
"""

from hamstersense.home_css import HOME_CSS  # noqa: E402

CSS = "<style>" + _BASE + HOME_CSS + _mask_css() + "</style>"


# ------------------------------------------------------------------ small HTML builders (all escape their text arguments)
def banner(kind: str, text_html: str, ic: str | None = None) -> str:
    """``kind``: ok | info | warn | bad. ``text_html`` must already be escaped / trusted HTML."""
    ic = ic or {"warn": "alert", "bad": "alert", "info": "info", "ok": "check"}[kind]
    return f'<div class="hs-banner {kind if kind != "ok" else ""}" role="{"alert" if kind == "bad" else "status"}">{icon(ic, 20)}<div>{text_html}</div></div>'


def tile(ic: str, label: str, value: str, sub: str, kind: str = "", small: bool = False) -> str:
    return (f'<div class="hs-tile {kind}"><div class="hs-tl">{icon(ic, 16)}<span>{e(label)}</span></div>'
            f'<div class="hs-tv{" sm" if small else ""}">{e(value)}</div><div class="hs-ts">{e(sub)}</div></div>')


def kv(rows: list[tuple[str, str]], strong: bool = False) -> str:
    return f'<div class="hs-kv{" strong" if strong else ""}">' + "".join(f'<div><span class="k">{e(k)}</span><span class="v">{e(v)}</span></div>' for k, v in rows) + "</div>"


def brand(name: str) -> str:
    return f'<div class="hs-brand"><div class="hs-logo">{icon("paw", 24)}</div><span class="hs-brandname">{e(name)}</span></div>'
