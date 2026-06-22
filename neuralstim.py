import os
import time
import numpy as np
import sounddevice as sd
import psychopy.visual
import psychopy.core
import matplotlib.pyplot as plt
import scipy

# ==========================================================
# CONFIGURATION
# ==========================================================
CONFIG = {
    # base settings
    "target_freq": 10,
    "stim_duration": 60.0,
    "carrier_freq": 432.0,

    # freq modulation
    "enable_freq_mod": False,
    "freq_mod_rate": 0.5,
    "freq_mod_amp": 0.4,
    "modulate_audio_freq": True,
    "modulate_visual_freq": True,

    # audio click fix
    "audio_ramp_duration": 0.001,

    "central_height_pct": 0.1,
    "color_bounds": {
        "R": (-0.7, 0.7),
        "G": (-0.7, 0.7),
        "B": (-0.7, 0.7)
    },
    "luminance_bounds": (-0.5, 0.3),
    # "luminance_mod_depth": 0.7,

    "fixation_duration": 1.0,
    "post_stim_rest": 1.0,
    "AUDIO_LATENCY": 0.0,
    "verbose": False,
    "sync_log_path": os.path.expanduser("~/.neuroentrain/sync_log.txt")
}

# latency measurement
LATENCY_CACHE = os.path.expanduser("~/.neuroentrain/audio_latency.dat")

def measure_audio_latency(sr=48000, duration=0.05):
    t = np.arange(int(sr * duration)) / sr
    impulse = np.zeros_like(t)
    impulse[0] = 1.0
    sd.default.dtype = 'float32'
    rec = sd.rec(int(sr * duration), samplerate=sr, channels=1)
    sd.play(impulse, samplerate=sr)
    sd.wait()
    corr = np.correlate(rec.flatten(), impulse, mode='full')
    delay_samples = np.argmax(corr) - len(impulse) + 1
    return delay_samples

# def load_or_measure_latency():
#     if CONFIG["AUDIO_LATENCY"] > 0:
#         return CONFIG["AUDIO_LATENCY"]
#     if os.path.exists(LATENCY_CACHE):
#         with open(LATENCY_CACHE, 'r') as f:
#             return float(f.read())
#     if CONFIG["verbose"]: print("[Latency] First run: measuring...")
#     lat = measure_audio_latency()
#     os.makedirs(os.path.dirname(LATENCY_CACHE), exist_ok=True)
#     with open(LATENCY_CACHE, 'w') as f:
#         f.write(f"{lat:.6f}")
#     if CONFIG["verbose"]: print(f"[Latency] Measured & saved: {lat:.4f}s")
#     return lat

def apply_ramp_envelope(window, ramp_len=1024, method='cosine'):
    window = np.asarray(window, dtype=float)
    envelope = window.copy()

    # transitions
    diffs = np.diff(window)
    rise_idx = np.where(diffs > 0.5)[0]
    fall_idx = np.where(diffs < -0.5)[0]

    if method in ('cosine', 'linear'):
        for i in rise_idx:
            start = i + 1
            end = min(start + ramp_len, len(window))
            length = end - start
            if length > 0:
                ramp = np.sin(np.linspace(0, np.pi/2, length))**2 if method == 'cosine' else np.linspace(0, 1, length)
                envelope[start:end] = np.where(window[start:end] > 0.5, ramp, envelope[start:end])

        for i in fall_idx:
            start = max(i - ramp_len + 1, 0)
            end = i + 1
            length = end - start
            if length > 0:
                ramp = np.cos(np.linspace(0, np.pi/2, length))**2 if method == 'cosine' else np.linspace(1, 0, length)
                envelope[start:end] = np.where(window[start:end] > 0.5, ramp, envelope[start:end])

    elif method == 'hann':
        from scipy.signal import windows
        from scipy.ndimage import convolve1d
        kernel = windows.hann(2 * ramp_len + 1)
        kernel /= kernel[ramp_len]
        envelope = convolve1d(window, kernel, mode='constant', cval=0)
    else:
        raise ValueError("method must be 'cosine', 'linear', or 'hann'")

    return np.clip(envelope, 0.0, 1.0)


# tone gen
def generate_am_tone(target_freq, carrier_freq, duration, sr=48000, ramp_dur=0.002, hard=False):
    n_samples = int(sr * duration)
    t = np.arange(n_samples) / sr
    # mod_phase = 2 * np.pi * target_freq * t
    mod_phase2 = np.cos(1 * np.pi * target_freq * t)
    # mod_phase2_sin = np.sin(2 * np.pi * target_freq * t)
    # envelope = 0.5 * (1.0 + np.cos(mod_phase))
    # ramp_len = int(sr * ramp_dur)
    # ramp = np.ones(n_samples)
    # ramp[:ramp_len] = np.linspace(0, 1, ramp_len)
    # ramp[-ramp_len:] = np.linspace(1, 0, ramp_len)
    # envelope = envelope * ramp

    tone = np.cos(1 * np.pi * carrier_freq * t)
    fact = (mod_phase2 > np.pi/6).astype(np.float32)
    fact = apply_ramp_envelope(fact, method='cosine')

    # tone = np.cos(2 * np.pi * carrier_freq * t)
    # fact_ramp_on  = (mod_phase2 > np.pi/6 and mod_phase2 < ((np.pi/6)+.01) and mod_phase2_sin > 0).astype(np.float32)
    # fact_ramp_off = (mod_phase2 > np.pi/6 and mod_phase2 < ((np.pi/6)+.01) and mod_phase2_sin < 0).astype(np.float32)
    # fact = fact * mod_phase2
    # fact = fact * .5 + .5
    # fact_ramp = fact[fact>0.]
    # fact_ramp_dur = np.float32(len(fact_ramp) * .2).astype(np.int32)
    # # print('dur:', fact_ramp_dur)
    # fact_ramp[:fact_ramp_dur] = np.linspace(0, 1, fact_ramp_dur)
    # fact_ramp[-fact_ramp_dur:] = np.linspace(1, 0, fact_ramp_dur)
    # fact[fact>0.] = fact_ramp
    # print(fact[:100])
    # asdf
    if hard:
        tone = tone * fact
    else:
        tone = tone * mod_phase2

    latency = .01 * sr
    # latency_samples = measure_audio_latency()
    latency_samples = int(latency)
    tone = np.concatenate([tone[latency_samples:], np.zeros(latency_samples)],0)

    # plt.plot(tone[:(1024*128*2)])
    # plt.show()

    return tone

def main():
    hard = False
    sd.default.latency = 'low'
    # latency = measure_audio_latency()
    # print('latency:', latency)
    # asdf

    win = psychopy.visual.Window(
        size=(1920, 1080), units='pix', fullscr=True,
        color='black', colorSpace='rgb', autoLog=False
    )

    bg_rect = psychopy.visual.Rect(
        win, width=win.size[0]+10, height=win.size[1]+10,
        units='pix', pos=(0,0), autoDraw=False
    )

    # central fixation
    central_size = int(win.size[1] * CONFIG["central_height_pct"])
    central_gauss = psychopy.visual.Circle(
        win, radius=central_size/2, color=[0,0,0], colorSpace='rgb',
        units='pix', pos=(0,0), autoDraw=False
    )

    fix_cross = psychopy.visual.GratingStim(
        win, size=0.3, mask='gauss', color='white', colorSpace='rgb', autoLog=False
    )

    rgb_bounds = [(CONFIG["color_bounds"][ch][0], CONFIG["color_bounds"][ch][1]) for ch in "RGB"]
    lum_min, lum_max = CONFIG["luminance_bounds"]

    # fixation
    fix_cross.draw()
    win.flip()
    psychopy.core.wait(CONFIG["fixation_duration"])

    stim_start = time.perf_counter()
    audio_start_ts = stim_start

    sig = generate_am_tone(
        target_freq=CONFIG["target_freq"],
        carrier_freq=CONFIG["carrier_freq"],
        duration=CONFIG["stim_duration"],
        sr=48000,
        ramp_dur=CONFIG["audio_ramp_duration"],
        hard=hard
    )

    fix_cross.draw()
    win.flip()

    sync_log = {
        "audio_onset": audio_start_ts,
        "visual_onset": time.perf_counter(),
        "visual_offset": None,
        # "latency_ms": latency * 1000,
        "target_freq": CONFIG["target_freq"]
    }

    stim_clock = psychopy.core.Clock()
    time.sleep(3)
    stim_clock.reset()
    sd.play(sig, 48000, blocking=False)
    phase = 0.0

    try:
        while stim_clock.getTime() < CONFIG["stim_duration"]:
            dt = win.flip()
            t = stim_clock.getTime()

            # if CONFIG["modulate_visual_freq"] and CONFIG["enable_freq_mod"]:
            #     f_inst = CONFIG["target_freq"] + CONFIG["freq_mod_amp"] * np.sin(2 * np.pi * CONFIG["freq_mod_rate"] * t)
            # else:
            f_inst = CONFIG["target_freq"]

            phase = 1 * np.pi * f_inst * t #+ (2*np.pi*CONFIG["freq_mod_rate"]*t)

            # rgb
            b_raw = 0.0 + 0.99 * 1*np.cos(1*phase)
            g_raw = 0.0 + 0.99 * 1*np.cos(1*phase + 2*np.pi/3)
            r_raw = 0.0 + 0.99 * 1*np.cos(1*phase + 4*np.pi/3)

            if hard:
                c_max = np.pi / 6
                r = (r_raw > c_max).astype(np.float32)
                g = (g_raw > c_max).astype(np.float32)
                b = (b_raw > c_max).astype(np.float32)

                r = np.clip(rgb_bounds[0][0] + (rgb_bounds[0][1] - rgb_bounds[0][0]) * r_raw, *rgb_bounds[0])
                g = np.clip(rgb_bounds[1][0] + (rgb_bounds[1][1] - rgb_bounds[1][0]) * g_raw, *rgb_bounds[1])
                b = np.clip(rgb_bounds[2][0] + (rgb_bounds[2][1] - rgb_bounds[2][0]) * b_raw, *rgb_bounds[2])
            else:
                r = (r_raw).astype(np.float32)
                g = (g_raw).astype(np.float32)
                b = (b_raw).astype(np.float32)
            central_gauss.color = [r, g, b]

            # background
            # lum = lum_min + (lum_max - lum_min) * (0.3 + 0.7 * np.cos(phase))
            fact = (0.1 + 0.9 * np.cos(phase))
            if hard:
                fact = (fact > np.pi/6).astype(np.float32)

            lum = lum_min + (lum_max - lum_min) * fact
            bg_rect.color = [lum, lum, lum]

            bg_rect.draw()
            central_gauss.draw()
            # fix_cross.draw()
            win.flip()

        sync_log["visual_offset"] = time.perf_counter()

    except KeyboardInterrupt:
        pass
    finally:
        sd.stop()

        # with open(CONFIG["sync_log_path"], 'a') as f:
        #     f.write(f"--- Run {time.strftime('%Y%m%d_%H%M%S')} ---\n")
        #     for k, v in sync_log.items():
        #         f.write(f"{k}: {v:.6f}\n")
        #     f.write("\n")

        # if CONFIG["verbose"]:
        #     onset_diff_ms = (sync_log["visual_onset"] - sync_log["audio_onset"]) * 1000
        #     print(f"[Sync] Audio onset: {sync_log['audio_onset']:.3f}")
        #     print(f"[Sync] Visual onset: {sync_log['visual_onset']:.3f}")
        #     print(f"[Sync] Onset offset: {onset_diff_ms:.1f} ms")
        #     print(f"[Sync] Visual offset: {sync_log['visual_offset']:.3f}")
        #     print(f"[Sync] Full log saved to {CONFIG['sync_log_path']}")

        # if CONFIG["post_stim_rest"] > 0:
        #     bg_rect.color = [lum_min, lum_min, lum_min]
        #     bg_rect.draw()
        #     fix_cross.draw()
        #     win.flip()
        #     psychopy.core.wait(CONFIG["post_stim_rest"])

        win.close()

if __name__ == '__main__':
    main()
