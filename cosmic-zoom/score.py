"""Original synthesised score, cut to the timeline: pads, sub, whooshes on every scale change, sparse sound design."""
import numpy as np, scipy.signal as ss, scipy.io.wavfile as wf
from timeline import *
from common import ROOT
SR = 48000; D = (TOTAL+CARD)/24; N = int(D*SR); t = np.arange(N)/SR; rng = np.random.default_rng(8); out = np.zeros((N, 2)); wet = np.zeros((N, 2)); T = {k: v/24 for k, v in T0.items()}
def env(a, b, fi, fo): return np.clip((t-a)/fi, 0, 1)**1.5*np.clip((b-t)/fo, 0, 1)**1.5
def add(x, pan=0., dry=.6, w=.7): p = (pan+1)*np.pi/4; s = np.stack([x*np.cos(p), x*np.sin(p)], 1)*1.3; out.__iadd__(s*dry); wet.__iadd__(s*w)
hz = lambda m: 440*2**((m-69)/12)
# chord bed: D minor-ish colours opening to major at Earth, thinning to clusters at the quantum end
S = [(0, T["cosmos"]+9.5, [38, 45, 50, 57, 62, 64]), (T["cosmos"]+8.5, T["cosmos"]+17.5, [34, 46, 53, 57, 62, 65]), (T["cosmos"]+16.5, T["planets"]+3.8, [41, 48, 53, 60, 64, 67]), (T["planets"]+2.8, T["earth"]+2.5, [36, 48, 55, 62, 64, 71]),
     (T["earth"]+1.5, T["earth"]+9.5, [41, 53, 57, 60, 64, 69, 72]), (T["earth"]+8.5, T["leaf"]+1, [43, 50, 59, 62, 66, 71, 74]), (T["leaf"], T["cell"]+1, [38, 50, 57, 62, 66, 73]), (T["cell"], T["dna"]+1, [34, 46, 53, 60, 62, 69]),
     (T["dna"], T["quantum"]+1, [40, 47, 55, 59, 62, 66]), (T["quantum"], T["quantum"]+7.4, [38, 45, 52, 57, 64]), (T["quantum"]+6.6, TOTAL/24+.6, [34, 41, 53, 57, 60, 64, 69])]
for a, b, ch in S:
    e = env(a, b, 1.6, 1.6); i0, i1 = max(0, int(a*SR)), min(N, int(b*SR)); tt = t[i0:i1]
    for k, m in enumerate(ch):
        x = np.zeros(i1-i0)
        for d in (-.055, .0, .06):
            f = hz(m+d); ph = rng.uniform(0, 6.28); vib = .8*np.sin(2*np.pi*(.11+.03*k)*tt+k)
            for h, g in ((1, 1), (2, .42), (3, .22), (4, .10), (5, .06), (6, .03)): x += g/(1+.004*f*h/8)*np.sin(2*np.pi*f*h*tt+ph*h+vib*h*.15)
        y = np.zeros(N); y[i0:i1] = x*(1+.25*np.sin(2*np.pi*.07*(k+1)*tt+k)); add(y*e*.020*(1.5 if m < 45 else 1), (-1)**k*.18*k*.6, .5, .8)
sub = np.sin(2*np.pi*np.cumsum(np.interp(t, [0, T["earth"], T["leaf"], T["quantum"], TOTAL/24], [36.7, 43.6, 36.7, 41.2, 29.1]))/SR); add(sub*.085*env(0, TOTAL/24+.5, 3, 1.5)*(1+.3*np.sin(2*np.pi*.13*t)), 0, 1, .1)
noise = rng.standard_normal(N)
def band(x, f, q=.7): b = ss.butter(2, [f*(1-q/2), f*(1+q/2)], 'band', fs=SR, output='sos'); return ss.sosfilt(b, x)
def whoosh(c, up, dn, amp, f0=180, f1=2400):
    i0, i1 = max(0, int((c-up)*SR)), min(N, int((c+dn)*SR)); n = i1-i0; tt = np.arange(n)/SR-up; e = np.where(tt < 0, np.exp(tt*4.2/up), np.exp(-tt*4.5/dn)); y = np.zeros(n); fr = np.geomspace(f0, f1, 7)
    for k, f in enumerate(fr): c_ = np.exp(-((np.interp(tt, [-up, 0, dn], [0, 6, 2.])-k)/1.1)**2); y += band(noise[i0:i1], f)*c_
    p = np.linspace(-.5, .5, n)*(1 if rng.random() < .5 else -1); s = np.zeros((N, 2)); s[i0:i1, 0] = y*e*np.cos((p+1)*np.pi/4); s[i0:i1, 1] = y*e*np.sin((p+1)*np.pi/4); out.__iadd__(s*amp*.7); wet.__iadd__(s*amp*.6)
def boom(c, amp=.4, f=52): x = np.where(t > c, np.exp(-(t-c)*2.0)*np.sin(2*np.pi*(f*(t-c)+16*(1-np.exp(-np.clip(t-c, 0, None)*7)))), 0)*np.clip((t-c)/.006, 0, 1); add(x*amp, 0, .9, .5)
for c, a in ((T["cosmos"]+15.2, .30), (T["planets"]+.3, .55), (T["planets"]+3.9, .40), (T["planets"]+6.3, .30), (T["earth"]+1.8, .30), (T["leaf"]+.3, .60), (T["cell"]+.2, .45), (T["dna"]+.2, .45), (T["quantum"]+.2, .5), (T["quantum"]+8.3, .45)): whoosh(c, 1.5, 1.3, a)
for c, a in ((T["planets"]+.35, .38), (T["earth"]+3.6, .30), (T["leaf"]+.35, .30), (T["cell"]+.25, .28), (T["quantum"]+.3, .35), (T["quantum"]+8.4, .42), (TOTAL/24-1.0, .55)): boom(c, a)
# wind through the atmospheric descent
w = sum(band(noise, f, .5)*(.6+.4*np.sin(2*np.pi*(.17+.05*k)*t+k*2)) for k, f in enumerate((240, 420, 760))); add(w*.055*env(T["earth"]+6.5, T["leaf"]+1.6, 4., 1.6), 0, .8, .4)
# birds in the garden
for k in range(9):
    c = T["earth"]+14.2+rng.uniform(0, 5.2); f = rng.uniform(2600, 4300)
    for j in range(rng.integers(2, 5)): s0 = c+j*.13; q = t-s0; m = (q > 0) & (q < .1); x = np.zeros(N); x[m] = np.sin(2*np.pi*(f*q[m]+rng.uniform(-6, 9)*900*q[m]**2))*np.sin(np.pi*q[m]/.1)**2; add(x*.018, rng.uniform(-.8, .8), .4, .9)
def bell(c, m, amp, dec=1.6, pan=0): 
    q = t[int(c*SR):min(N, int((c+dec*4)*SR))]-c; f = hz(m); y = np.zeros(N); y[int(c*SR):int(c*SR)+len(q)] = (np.sin(2*np.pi*f*q)+.35*np.sin(2*np.pi*f*2.01*q)*np.exp(-q*3)+.18*np.sin(2*np.pi*f*3.98*q)*np.exp(-q*6))*np.exp(-q/dec*2.2)*np.clip(q/.004, 0, 1); add(y*amp, pan, .4, 1.)
for k, m in enumerate([74, 81, 76, 86, 79, 88, 81, 93, 84, 88]): bell(1.4+k*1.15+rng.uniform(-.1, .1), m, .020, 2.4, rng.uniform(-.7, .7))
for k in range(13): bell(T["cosmos"]+15.6+k*.42, [77, 84, 81, 88, 79, 89][k % 6]+rng.choice([0, 0, 12]), .013, 1.8, rng.uniform(-.8, .8))
for k in range(26):                                                     # cytoplasm bubbles
    c = T["cell"]+.3+rng.uniform(0, 5.3); q = t-c; m = (q > 0) & (q < .16); x = np.zeros(N); f = rng.uniform(260, 760); x[m] = np.sin(2*np.pi*(f*q[m]+f*2.6*q[m]**2))*np.exp(-q[m]*26); add(x*.055, rng.uniform(-.8, .8), .5, .6)
for k in range(40): bell(T["dna"]+.35+k*.16, [71, 74, 78, 83, 86, 83, 78, 74][k % 8], .0125, .6, .75*np.sin(k*.9))      # the helix: a turning arpeggio
z = np.zeros(N); 
for k, f in enumerate((1180, 1730, 2390, 3110)): z += np.sin(2*np.pi*f*t+2.4*np.sin(2*np.pi*(5+k*1.7)*t))*(rng.random()*.5+.5)*(.5+.5*np.sin(2*np.pi*(.6+.23*k)*t+k))
add(z*.0075*env(T["quantum"]+7.6, TOTAL/24, 1.6, 1.0), .2, .3, 1.)
r = np.clip((t-(TOTAL/24-3.2))/2.4, 0, 1)*np.clip((TOTAL/24-.75-t)/.05, 0, 1); add(band(noise, 1500, 1.2)*r**2.6*.16, 0, .6, .5)
n = int(3.4*SR); ir = rng.standard_normal((n, 2))*np.exp(-np.arange(n)/SR*2.0)[:, None]; ir = ss.sosfilt(ss.butter(1, [180, 5200], 'band', fs=SR, output='sos'), ir, axis=0); ir[:int(.018*SR)] = 0; ir /= np.sqrt((ir**2).sum(0))
mix = out+.55*np.stack([ss.fftconvolve(wet[:, c], ir[:, c])[:N] for c in (0, 1)], 1); mix = ss.sosfilt(ss.butter(2, 26, 'high', fs=SR, output='sos'), mix, axis=0)
mix *= (np.clip(t/1.5, 0, 1)*np.clip((D-t)/2.5, 0, 1))[:, None]; mix /= np.percentile(np.abs(mix), 99.9)/.62; mix = np.tanh(mix*1.05)*.86; wf.write(f"{ROOT}/score.wav", SR, (mix*32767).astype(np.int16)); print("score", D, "rms", np.sqrt((mix**2).mean()))
