# app.py
# Streamlit Prompt → Music (Local Synth + OpenAI TTS)
# Python 3.8 compatible

import os
import io
import json
import math
import struct
import wave
from typing import Optional

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

# -------------------- App setup --------------------
st.set_page_config(
    page_title="Prompt → Music (Local Synth + OpenAI TTS)",
    page_icon="🎵",
    layout="centered",
)

# Load .env so OPENAI_API_KEY becomes available
load_dotenv()

# -------------------- Audio synth (no third-party) --------------------
SAMPLE_RATE = 44100

NOTE_FREQS = {
    "C4": 261.63, "C#4": 277.18, "Db4": 277.18, "D4": 293.66, "D#4": 311.13, "Eb4": 311.13,
    "E4": 329.63, "F4": 349.23, "F#4": 369.99, "Gb4": 369.99, "G4": 392.00, "G#4": 415.30,
    "Ab4": 415.30, "A4": 440.00, "A#4": 466.16, "Bb4": 466.16, "B4": 493.88,
    "C5": 523.25, "D5": 587.33, "E5": 659.25, "F5": 698.46, "G5": 783.99, "A5": 880.00, "B5": 987.77
}

CHORD_MAP = {
    "C": ["C4", "E4", "G4"],
    "Dm": ["D4", "F4", "A4"],
    "Em": ["E4", "G4", "B4"],
    "F": ["F4", "A4", "C5"],
    "G": ["G4", "B4", "D5"],
    "Am": ["A4", "C5", "E5"],
    "E": ["E4", "G#4", "B4"],
    "D": ["D4", "F#4", "A4"],
    "Bm": ["B4", "D5", "F#4"],
    "A": ["A4", "C#4", "E4"],
}


def _sine(freq, duration, vol=0.25):
    n = int(SAMPLE_RATE * duration)
    two_pi_f = 2 * math.pi * freq
    for i in range(n):
        yield vol * math.sin(two_pi_f * (i / float(SAMPLE_RATE)))


def _envelope(samples, attack=0.01, release=0.05):
    samples = list(samples)
    n = len(samples)
    a = int(SAMPLE_RATE * attack)
    r = int(SAMPLE_RATE * release)
    out = []
    for i, s in enumerate(samples):
        if i < a:
            gain = i / float(max(1, a))
        elif i > n - r:
            gain = max(0.0, (n - i) / float(max(1, r)))
        else:
            gain = 1.0
        out.append(s * gain)
    return out


def _mix_tracks(tracks):
    if not tracks:
        return []
    max_len = max(len(t) for t in tracks)
    out = [0.0] * max_len
    for t in tracks:
        for i, v in enumerate(t):
            out[i] += v
    # normalize if needed
    peak = 1e-6
    for x in out:
        ax = abs(x)
        if ax > peak:
            peak = ax
    if peak > 1.0:
        out = [x / peak for x in out]
    return out


def _to_bytes_wav(samples):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(SAMPLE_RATE)
        for s in samples:
            s16 = int(max(-1.0, min(1.0, s)) * 32767)
            wf.writeframes(struct.pack("<h", s16))
    return buf.getvalue()


def render_note(name, dur, vol=0.25):
    f = NOTE_FREQS.get(name, 440.0)
    return _envelope(list(_sine(f, dur, vol)))


def render_chord(chord_name, dur, vol=0.18):
    notes = CHORD_MAP.get(chord_name, ["C4", "E4", "G4"])
    if not notes:
        return []
    per = vol / float(len(notes))
    parts = []
    for n in notes:
        parts.append(_envelope(list(_sine(NOTE_FREQS.get(n, 440.0), dur, vol=per))))
    return _mix_tracks(parts)


# -------------------- OpenAI helpers --------------------
def get_client(user_key: Optional[str]):
    key = (user_key or os.getenv("OPENAI_API_KEY") or "").strip()
    if not key:
        st.error("Set OPENAI_API_KEY in .env or enter it in the sidebar.")
        st.stop()
    return OpenAI(api_key=key)


SYSTEM_SPEC = (
    "You are a meticulous music arranger.\n"
    "Given a user prompt, output STRICT JSON with fields:\n"
    "- title: string\n"
    "- bpm: integer between 60 and 180\n"
    "- key: string like \"C\", \"Gm\"\n"
    "- time_signature: \"4/4\"\n"
    "- chord_progression: array of chord names per bar (e.g., [\"C\",\"Am\",\"F\",\"G\"])\n"
    "- melody: array [{ \"note\":\"C4\",\"dur_beats\":1 }] (16-32 notes)\n"
    "- lyrics: { \"verse1\": \"...\", \"chorus\": \"...\", \"verse2\":\"...\" }\n"
    "No prose. JSON only. Keep notes within C4..B5.\n"
)


def ask_song_spec(client, user_prompt):
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_SPEC},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.6,
        response_format={"type": "json_object"},
    )
    content = resp.choices[0].message.content
    return json.loads(content)


def _extract_audio_bytes(obj):
    """
    Defensive extractor for different SDK return shapes:
    - If it has .read(), call it.
    - Else if it has .content, use it.
    - Else if it's already bytes/bytearray, return bytes(obj).
    - Else if it has .to_bytes(), call it.
    """
    if isinstance(obj, (bytes, bytearray)):
        return bytes(obj)

    rd = getattr(obj, "read", None)
    if callable(rd):
        return rd()

    content = getattr(obj, "content", None)
    if isinstance(content, (bytes, bytearray)):
        return bytes(content)

    to_b = getattr(obj, "to_bytes", None)
    if callable(to_b):
        return to_b()

    raise TypeError("Unable to extract audio bytes from TTS response")


def tts_bytes_force_wav(client, model, voice_id, text):
    """
    Force WAV output. Try response_format='wav' first, then format='wav'.
    Return raw bytes or raise the original error.
    """
    try:
        obj = client.audio.speech.create(
            model=model,
            voice=voice_id,
            input=text,
            response_format="wav",
        )
        return _extract_audio_bytes(obj)
    except TypeError:
        # some SDK builds require 'format' instead
        obj = client.audio.speech.create(
            model=model,
            voice=voice_id,
            input=text,
            format="wav",
        )
        return _extract_audio_bytes(obj)


def get_tts_wav_or_raise(client, voice_id, text):
    """
    Try models in order: tts-1, gpt-4o-mini-tts.
    Return WAV bytes or raise the last error.
    """
    last_err = None
    for model in ("tts-1", "gpt-4o-mini-tts"):
        try:
            return tts_bytes_force_wav(client, model, voice_id, text)
        except Exception as e:
            last_err = e
    raise last_err or RuntimeError("Unknown TTS error")


def _wav_bytes_to_float_samples(wav_bytes, gain=1.0):
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        n = wf.getnframes()
        frames = wf.readframes(n)
        # mono, 16-bit
        samples = list(struct.unpack("<" + "h" * n, frames))
        return [s / 32767.0 * gain for s in samples]


# -------------------- UI --------------------
st.title("🎵 Prompt → Music (Local Synth + OpenAI TTS)")
st.caption("Local WAV synthesis (melody + chords) + optional OpenAI voice-over. No third-party libs.")

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("OpenAI API Key (optional if in .env)", type="password")

    default_prompt = (
        "एक मिनट की रोमांटिक हिंदी पॉप सॉन्ग: 100–110 BPM, मेजर स्केल, बॉलीवुड वाइब। "
        "कहानी: बारिश की शाम, दो लोग छतरी के नीचे, सपनों में खोए। "
        "कोरस में 'तेरे संग बारिश में' लाइन कैची हो।"
    )
    user_prompt = st.text_area("Song prompt", value=default_prompt, height=140)

    st.markdown("**Voice (TTS)**")
    KNOWN_VOICES = ["alloy", "verse", "aria", "onyx", "eagle", "sage"]
    voice_choice = st.selectbox("Select a voice", KNOWN_VOICES, index=0)
    custom_voice = st.text_input("Or type a custom voice id (optional)", value="")
    voice_primary = (custom_voice.strip() or voice_choice)

    duet = st.toggle("Add duet voice?")
    if duet:
        voice2_choice = st.selectbox("Duet voice", KNOWN_VOICES, index=1, key="v2sel")
        custom_voice2 = st.text_input("Custom duet voice id", value="", key="v2custom")
        voice_secondary = (custom_voice2.strip() or voice2_choice)
    else:
        voice_secondary = None

    tts_enabled = st.toggle("Generate voice-over from lyrics", value=True)
    tts_section = st.selectbox("Which lyrics section?", ["full", "verse1", "chorus", "verse2"])

    inst_gain = st.slider("Instrumental volume", 0.0, 1.0, 0.7, 0.05)
    voice_gain = st.slider("Voice volume", 0.0, 1.0, 0.9, 0.05)

    st.markdown("---")
    if st.button("🔊 Test TTS (Hello in Hindi)"):
        try:
            client = get_client(api_key)
            test_text = "नमस्ते! यह एक परीक्षण आवाज़ है।"
            test_bytes = get_tts_wav_or_raise(client, voice_primary, test_text)
            st.audio(test_bytes, format="audio/wav")
            st.success("TTS OK — you should hear audio above.")
        except Exception as e:
            st.error(f"TTS test failed: {e.__class__.__name__}: {e}")

    make_button = st.button("🎶 Create Song")


if make_button:
    client = get_client(api_key)

    with st.status("Asking GPT for arrangement…", expanded=False) as s:
        spec = ask_song_spec(client, user_prompt)
        s.update(label="Synthesizing audio…")

    # ---- Parse spec safely ----
    bpm = spec.get("bpm", 100)
    try:
        bpm = int(bpm)
    except Exception:
        bpm = 100
    bpm = max(60, min(180, bpm))
    sec_per_beat = 60.0 / float(bpm)

    chords = spec.get("chord_progression") or ["C", "Am", "F", "G"]
    melody = spec.get("melody") or [{"note": "C4", "dur_beats": 1}] * 16
    lyrics = spec.get("lyrics") or {}
    title = spec.get("title") or "Untitled"
    ts = spec.get("time_signature") or "4/4"

    # ---- Instrumental: pad chords (1 bar each, assume 4/4) ----
    instrumental = []
    for ch in chords:
        instrumental.extend(render_chord(ch, dur=4 * sec_per_beat, vol=0.24 * inst_gain))

    # ---- Lead melody on top ----
    lead = []
    for n in melody:
        note = n.get("note", "C4")
        try:
            beats = float(n.get("dur_beats", 1))
        except Exception:
            beats = 1.0
        lead.extend(render_note(note, dur=beats * sec_per_beat, vol=0.30 * inst_gain))

    # ---- Align lengths and mix ----
    L = max(len(instrumental), len(lead))
    if len(instrumental) < L:
        instrumental.extend([0.0] * (L - len(instrumental)))
    if len(lead) < L:
        lead.extend([0.0] * (L - len(lead)))
    music_mix = _mix_tracks([instrumental, lead])

    # ---- Optional TTS voice over ----
    voice_tracks = []
    if tts_enabled:
        if tts_section == "full":
            if lyrics:
                parts = [k.upper() + ":\n" + str(lyrics.get(k, "")) for k in lyrics]
                section_text = "\n\n".join(parts)
            else:
                section_text = "ला ला ला..."
        else:
            section_text = lyrics.get(tts_section, "ला ला ला...")

        # Hint to encourage softer, Bollywood-like cadence (still TTS, not true singing)
        section_text = section_text + "\n\n" + " गाते हुए, नरम भाव के साथ, हल्की बॉलीवुड शैली में। "
        section_text = section_text.strip()
        if len(section_text) > 1200:
            section_text = section_text[:1200] + "…"

        try:
            vbytes = get_tts_wav_or_raise(client, voice_primary, section_text)
            voice1 = _wav_bytes_to_float_samples(vbytes, gain=voice_gain)
            voice_tracks.append(voice1)

            if duet and voice_secondary:
                v2bytes = get_tts_wav_or_raise(client, voice_secondary, section_text)
                voice2 = _wav_bytes_to_float_samples(v2bytes, gain=voice_gain * 0.9)
                voice_tracks.append(voice2)
        except Exception as e:
            st.error(f"TTS failed: {e.__class__.__name__}: {e}")

    # ---- Mix music + voices (pad if needed) ----
    all_tracks = [music_mix]
    for vt in voice_tracks:
        if len(vt) < len(music_mix):
            vt = vt + [0.0] * (len(music_mix) - len(vt))
        elif len(vt) > len(music_mix):
            all_tracks[0] = all_tracks[0] + [0.0] * (len(vt) - len(all_tracks[0]))
        all_tracks.append(vt)

    final_mix = _mix_tracks(all_tracks)
    wav_bytes = _to_bytes_wav(final_mix)

    # ---- UI output ----
    st.subheader("🎧 {}".format(title))
    st.write("**Key**: {} • **Tempo**: {} BPM • **Time**: {}".format(spec.get("key", "?"), bpm, ts))

    with st.expander("Lyrics"):
        st.code(json.dumps(lyrics, indent=2), language="json")

    with st.expander("Arrangement JSON"):
        st.code(json.dumps(spec, indent=2), language="json")

    st.audio(wav_bytes, format="audio/wav")
    st.download_button(
        "⬇️ Download WAV",
        data=wav_bytes,
        file_name="{}.wav".format(title.replace(" ", "_")),
        mime="audio/wav",
    )
    st.success("Done!")
