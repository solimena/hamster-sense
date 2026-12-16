"""CSS of the consumer home dashboard (traffic lights, profile card)."""

HOME_CSS = """
.hs-profile{display:flex;gap:14px;align-items:center}.hs-pinfo{min-width:0;flex:1}
.hs-photo{flex:0 0 112px;width:112px;height:112px;border-radius:16px;overflow:hidden;background:#DFEAE0;display:flex;align-items:center;justify-content:center;color:#426B50}
.hs-photo img{width:100%;height:100%;object-fit:cover;display:block}
.hs-light{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;font-weight:600;font-size:14px;border:2px solid transparent}
.hs-light.big{font-size:20px;padding:8px 16px}.hs-light svg{flex:0 0 auto}
.hs-l-green.hs-light{background:#E3F1E7;color:#1E5C36;border-color:#2F7D4F}.hs-l-yellow.hs-light{background:#FBF0D5;color:#7A4E00;border-color:#B7791F}
.hs-l-red.hs-light{background:#FBE3E1;color:#8C1D18;border-color:#B3261E}.hs-l-grey.hs-light{background:#ECEFEC;color:#4B5651;border-color:#9AA39E;border-style:dashed}
.hs-overall{display:flex;flex-direction:column;gap:8px;align-items:flex-start}
.hs-doms{display:flex;flex-direction:column;gap:8px}.hs-dom{display:flex;flex-wrap:wrap;gap:6px 10px;align-items:center;justify-content:space-between}
.hs-dn{font-weight:600;flex:1 1 150px}.hs-tag{font-size:12px;color:#5B6761;background:#F1F3F0;border-radius:6px;padding:2px 6px}
.hs-key{display:flex;flex-direction:column;gap:4px;padding:10px 0;border-top:1px solid #E1E5DF}.hs-kt{font-weight:700}.hs-kb{color:#25332B}
"""
