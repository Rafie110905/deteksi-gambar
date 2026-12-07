"""
Modul notifikasi suara terpadu untuk Halaman Public (Scanner) dan Panel Admin.

Menggunakan:
- **Opsi 2 (Lonceng Bandara / Informasi)**: Chime 3 nada metalik yang hangat
  (`C5-E5-G5` untuk `rapi`, `G5-D#5-A#4` untuk `berantakan`) via Web Audio API,
  diikuti langsung oleh file audio ElevenLabs `assets/audio/rapi.mp3` atau
  `assets/audio/berantakan.mp3`.
- Deduplikasi berbasis `event_id` di sisi browser (`window.__shoeAudioState.playedIds`)
  agar tidak pernah memutar ulang suara yang sama saat Streamlit melakukan rerun.
- Tombol kontrol langsung (Tes Rapi, Tes Berantakan, Stop) yang sekaligus
  membuka izin autoplay browser di HP Android / iOS.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import streamlit as st

AUDIO_DIR = Path(__file__).resolve().parent.parent / "assets" / "audio"
VALID_LABELS = ("rapi", "berantakan")


@dataclass(frozen=True)
class SoundEvent:
    event_id: str
    label: str  # "rapi" | "berantakan"


@lru_cache(maxsize=2)
def _load_audio_data_uri(label: str) -> str:
    if label not in VALID_LABELS:
        raise ValueError(f"Label suara tidak valid: {label}")
    path = (AUDIO_DIR / f"{label}.mp3").resolve()
    try:
        path.relative_to(AUDIO_DIR.resolve())
    except ValueError as exc:
        raise ValueError("Path audio tidak valid.") from exc
    if not path.exists():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:audio/mpeg;base64,{b64}"


_SOUND_HTML = """
<div class="snd-bar">
  <div class="snd-info">
    <span id="snd-dot" class="snd-dot"></span>
    <span id="snd-status" class="snd-status">🔊 Notif suara siap (Lonceng Bandara + Suara)</span>
  </div>
  <div class="snd-actions">
    <button id="btn-unlock" type="button" class="snd-btn warn hidden">🔊 Izinkan Audio</button>
    <button id="btn-test-rapi" type="button" class="snd-btn ok">🔔 Tes Rapi</button>
    <button id="btn-test-ber" type="button" class="snd-btn bad">🔔 Tes Berantakan</button>
    <button id="btn-stop" type="button" class="snd-btn">⏹ Stop</button>
  </div>
</div>
"""

_SOUND_CSS = """
.snd-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 8px 12px;
  border-radius: 12px;
  border: 1px solid #cbd5e1;
  background: #ffffff;
  font-family: system-ui, -apple-system, sans-serif;
  margin-bottom: 6px;
}
.snd-info {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 180px;
  flex: 1 1 220px;
}
.snd-dot {
  width: 9px;
  height: 9px;
  border-radius: 999px;
  background: #2563eb;
  flex-shrink: 0;
}
.snd-dot.playing {
  background: #10b981;
  box-shadow: 0 0 0 4px rgba(16, 185, 129, 0.2);
}
.snd-dot.muted {
  background: #94a3b8;
}
.snd-status {
  font-size: 13px;
  font-weight: 600;
  color: #1e293b;
}
.snd-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.snd-btn {
  padding: 5px 10px;
  border-radius: 8px;
  border: 1px solid #cbd5e1;
  background: #f8fafc;
  color: #0f172a;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}
.snd-btn:hover {
  opacity: 0.85;
}
.snd-btn.ok {
  border-color: #10b981;
  color: #065f46;
  background: #ecfdf5;
}
.snd-btn.bad {
  border-color: #ef4444;
  color: #991b1b;
  background: #fef2f2;
}
.snd-btn.warn {
  border-color: #d97706;
  color: #92400e;
  background: #fef3c7;
}
.hidden {
  display: none;
}
"""


def _build_sound_js() -> str:
    rapi_uri = _load_audio_data_uri("rapi")
    ber_uri = _load_audio_data_uri("berantakan")
    return f"""
export default function(component) {{
  const {{ data, parentElement }} = component;
  const dot = parentElement.querySelector('#snd-dot');
  const statusEl = parentElement.querySelector('#snd-status');
  const btnUnlock = parentElement.querySelector('#btn-unlock');
  const btnRapi = parentElement.querySelector('#btn-test-rapi');
  const btnBer = parentElement.querySelector('#btn-test-ber');
  const btnStop = parentElement.querySelector('#btn-stop');

  const RAPI_SRC = "{rapi_uri}";
  const BERANTAKAN_SRC = "{ber_uri}";

  if (!window.__shoeAudioState) {{
    window.__shoeAudioState = {{
      ctx: null,
      audio: null,
      timer: null,
      playedIds: new Set(),
      pendingRetry: null
    }};
  }}
  const S = window.__shoeAudioState;

  function setStatus(text, stateCls) {{
    statusEl.textContent = text;
    dot.className = 'snd-dot' + (stateCls ? ' ' + stateCls : '');
  }}

  function getCtx() {{
    if (!S.ctx) {{
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (AudioCtx) S.ctx = new AudioCtx();
    }}
    if (S.ctx && S.ctx.state === 'suspended') {{
      S.ctx.resume().catch(() => {{}});
    }}
    return S.ctx;
  }}

  function stopPlayback(silent = false) {{
    if (S.timer) {{
      clearTimeout(S.timer);
      S.timer = null;
    }}
    if (S.audio) {{
      try {{
        S.audio.pause();
        S.audio.currentTime = 0;
      }} catch (_) {{}}
      S.audio = null;
    }}
    if (!silent) {{
      setStatus('🔊 Notif suara siap (Lonceng Bandara + Suara)', '');
    }}
  }}

  // Opsi 2: Lonceng Bandara / Informasi (Chime 3 nada metalik realistis)
  function bellHit(freq, startOffset, decay, gainScale, volume) {{
    const ac = getCtx();
    if (!ac) return;
    const masterVol = Math.max(0.05, Math.min(1.0, volume)) * gainScale;
    const t0 = ac.currentTime + startOffset;
    const partials = [
      {{ mult: 1.0, amp: 0.65, dec: decay }},
      {{ mult: 2.0, amp: 0.25, dec: decay * 0.65 }},
      {{ mult: 3.01, amp: 0.12, dec: decay * 0.4 }}
    ];
    partials.forEach((p) => {{
      const osc = ac.createOscillator();
      const gain = ac.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq * p.mult, t0);
      gain.gain.setValueAtTime(0.0001, t0);
      gain.gain.exponentialRampToValueAtTime(Math.max(0.005, masterVol * p.amp), t0 + 0.008);
      gain.gain.exponentialRampToValueAtTime(0.0001, t0 + p.dec);
      osc.connect(gain);
      gain.connect(ac.destination);
      osc.start(t0);
      osc.stop(t0 + p.dec + 0.05);
    }});
  }}

  function playNotification(label, volume = 0.85, isTest = false) {{
    const isRapi = label === 'rapi';
    stopPlayback(true);
    btnUnlock.classList.add('hidden');
    S.pendingRetry = null;

    setStatus(
      (isTest ? '🔔 Tes Suara: ' : '🔔 Memutar Notif: ') + (isRapi ? 'SEPATU RAPI' : 'SEPATU BERANTAKAN'),
      'playing'
    );

    // Chime 3 nada (Opsi 2)
    let voiceDelayMs = 950;
    if (isRapi) {{
      bellHit(523.25, 0.00, 0.65, 0.85, volume); // C5
      bellHit(659.25, 0.18, 0.65, 0.85, volume); // E5
      bellHit(783.99, 0.36, 0.95, 0.95, volume); // G5
      voiceDelayMs = 920;
    }} else {{
      bellHit(783.99, 0.00, 0.55, 0.90, volume); // G5
      bellHit(622.25, 0.19, 0.55, 0.90, volume); // D#5
      bellHit(466.16, 0.38, 0.90, 0.95, volume); // A#4
      voiceDelayMs = 950;
    }}

    const src = isRapi ? RAPI_SRC : BERANTAKAN_SRC;
    if (!src) {{
      setStatus('⚠️ File audio MP3 tidak ditemukan, hanya lonceng diputar.', '');
      return;
    }}

    S.timer = setTimeout(() => {{
      const audio = new Audio(src);
      audio.volume = Math.max(0.05, Math.min(1.0, volume));
      S.audio = audio;
      audio.onended = () => {{
        if (S.audio === audio) {{
          S.audio = null;
          setStatus('🔊 Notif suara siap (Lonceng Bandara + Suara)', '');
        }}
      }};
      audio.play().catch(() => {{
        // Browser HP memblokir autoplay sebelum ada sentuhan user
        S.pendingRetry = {{ label, volume }};
        btnUnlock.classList.remove('hidden');
        setStatus('🔇 Sentuh "Izinkan Audio" untuk memutar suara di perangkat ini.', 'muted');
      }});
    }}, voiceDelayMs);
  }}

  btnRapi.onclick = () => {{
    getCtx();
    playNotification('rapi', data && data.volume ? data.volume : 0.85, true);
  }};
  btnBer.onclick = () => {{
    getCtx();
    playNotification('berantakan', data && data.volume ? data.volume : 0.85, true);
  }};
  btnStop.onclick = () => stopPlayback(false);
  btnUnlock.onclick = () => {{
    getCtx();
    const retry = S.pendingRetry;
    btnUnlock.classList.add('hidden');
    if (retry) {{
      playNotification(retry.label, retry.volume, false);
    }} else {{
      setStatus('🔊 Audio diizinkan & siap.', '');
    }}
  }};

  const enabled = !data || data.enabled !== false;
  const volume = data && typeof data.volume === 'number' ? data.volume : 0.85;

  if (!enabled) {{
    stopPlayback(true);
    setStatus('🔇 Notifikasi suara dimatikan.', 'muted');
    return;
  }}

  if (data && data.event_id && (data.label === 'rapi' || data.label === 'berantakan')) {{
    if (!S.playedIds.has(data.event_id)) {{
      S.playedIds.add(data.event_id);
      if (S.playedIds.size > 100) {{
        const first = S.playedIds.values().next().value;
        S.playedIds.delete(first);
      }}
      playNotification(data.label, volume, false);
    }}
  }}
}}
"""


_V2_AVAILABLE = hasattr(st.components, "v2") and hasattr(st.components.v2, "component")
_SOUND_COMPONENT = (
    st.components.v2.component(
        "shoe_sound_notifier_v2",
        html=_SOUND_HTML,
        css=_SOUND_CSS,
        js=_build_sound_js(),
    )
    if _V2_AVAILABLE
    else None
)


def render_sound_player(
    key: str,
    event: Optional[SoundEvent] = None,
    enabled: bool = True,
    volume: float = 0.85,
) -> None:
    """
    Merender bar kontrol suara dan memutar notifikasi Opsi 2 (Lonceng Bandara + MP3)
    maksimal 1 kali untuk setiap `event.event_id` yang unik.
    """
    payload = {
        "enabled": bool(enabled),
        "volume": float(max(0.1, min(1.0, volume))),
        "event_id": event.event_id if (enabled and event is not None) else None,
        "label": event.label if (enabled and event is not None and event.label in VALID_LABELS) else None,
    }
    if _SOUND_COMPONENT is not None:
        try:
            _SOUND_COMPONENT(key=key, data=payload)
            return
        except Exception:
            pass

    # Fallback aman pada environment tanpa components.v2 (mis. AppTest)
    if enabled and event is not None and event.label in VALID_LABELS:
        st.caption(f"🔔 Notifikasi suara: **{event.label.upper()}**")
