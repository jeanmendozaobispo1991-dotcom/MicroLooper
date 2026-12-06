#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_audio_formats/juce_audio_formats.h>
#include <array>
#include <atomic>
#include <cmath>
#include <memory>
#include <vector>

// Micro Looper (sampler): carga cualquier sample, repite un fragmento (slice) en bucle
// y lo toca con MIDI. Con slices de pocos ms el bucle se vuelve un tono (sierra).

struct Sample
{
    juce::AudioBuffer<float> buf; double sr = 44100.0;
    std::vector<juce::AudioBuffer<float>> mips;   // versiones filtradas a 1/2, 1/4, 1/8... (anti-aliasing al subir el pitch)
};

// Reduce a la mitad con un filtro pasa-bajos (sinc con ventana Blackman, 31 coeficientes, sin retardo)
static juce::AudioBuffer<float> halveBuffer (const juce::AudioBuffer<float>& in)
{
    static const std::array<float, 31> h = []
    {
        std::array<float, 31> c {}; double sum = 0.0;
        for (int k = 0; k < 31; ++k)
        {
            const double x = k - 15, pi = juce::MathConstants<double>::pi;
            const double sinc = x == 0.0 ? 0.5 : std::sin (0.5 * pi * x) / (pi * x);           // corte en 1/4 de fs
            const double w = 0.42 - 0.5 * std::cos (2.0 * pi * k / 30.0) + 0.08 * std::cos (4.0 * pi * k / 30.0);
            c[(size_t) k] = (float) (sinc * w); sum += sinc * w;
        }
        for (auto& v : c) v = (float) (v / sum);
        return c;
    }();
    const int n = in.getNumSamples(), m = (n + 1) / 2;
    juce::AudioBuffer<float> out (in.getNumChannels(), m);
    for (int ch = 0; ch < in.getNumChannels(); ++ch)
    {
        const float* x = in.getReadPointer (ch);
        float* y = out.getWritePointer (ch);
        for (int i = 0; i < m; ++i)
        {
            float acc = 0.0f;
            for (int k = 0; k < 31; ++k)
            {
                const int j = 2 * i + k - 15;
                if (j >= 0 && j < n) acc += h[(size_t) k] * x[j];
            }
            y[i] = acc;
        }
    }
    return out;
}
struct Region { int start = 0, len = 2; double outSecs = 0.01; };

class MicroLooper final : public juce::AudioProcessor
{
public:
    MicroLooper()
        : AudioProcessor (BusesProperties().withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
          apvts (*this, nullptr, "STATE", createLayout())
    {
        fm.registerBasicFormats();
    }

    static juce::AudioProcessorValueTreeState::ParameterLayout createLayout()
    {
        using namespace juce;
        AudioProcessorValueTreeState::ParameterLayout l;
        l.add (std::make_unique<AudioParameterChoice> (ParameterID { "mode", 1 }, "Loop mode",
                   StringArray { "Note pitch", "Rate loop" }, 1));
        l.add (std::make_unique<AudioParameterChoice> (ParameterID { "div", 1 }, "Division",
                   StringArray { "4/1", "2/1", "1/1", "1/2", "1/4", "1/8", "1/16", "1/32", "1/64", "1/128" }, 4));
        l.add (std::make_unique<AudioParameterBool> (ParameterID { "sync", 1 }, "BPM sync", true));
        l.add (std::make_unique<AudioParameterBool> (ParameterID { "trip", 1 }, "Triplet", false));
        l.add (std::make_unique<AudioParameterBool> (ParameterID { "dot", 1 }, "Dotted", false));
        l.add (std::make_unique<AudioParameterFloat> (ParameterID { "length", 1 }, "Loop length (ms)",
                   NormalisableRange<float> (0.05f, 500.0f, 0.01f, 0.3f), 10.0f));
        l.add (std::make_unique<AudioParameterFloat> (ParameterID { "start", 1 }, "Position (%)",
                   NormalisableRange<float> (0.0f, 100.0f, 0.001f), 0.0f));
        l.add (std::make_unique<AudioParameterBool> (ParameterID { "reverse", 1 }, "Reverse", false));
        l.add (std::make_unique<AudioParameterFloat> (ParameterID { "release", 1 }, "Release (ms)",
                   NormalisableRange<float> (5.0f, 2000.0f, 1.0f, 0.4f), 80.0f));
        l.add (std::make_unique<AudioParameterFloat> (ParameterID { "volume", 1 }, "Volume",
                   NormalisableRange<float> (0.0f, 1.0f, 0.001f), 0.7f));
        l.add (std::make_unique<AudioParameterFloat> (ParameterID { "pitch", 1 }, "Pitch (semitones)",
                   NormalisableRange<float> (-24.0f, 24.0f, 0.01f), 0.0f));
        l.add (std::make_unique<AudioParameterFloat> (ParameterID { "attack", 1 }, "Attack (ms)",
                   NormalisableRange<float> (0.5f, 2000.0f, 0.1f, 0.4f), 2.0f));
        l.add (std::make_unique<AudioParameterFloat> (ParameterID { "hold", 1 }, "Hold (ms)",
                   NormalisableRange<float> (0.0f, 2000.0f, 0.1f, 0.4f), 0.0f));
        l.add (std::make_unique<AudioParameterFloat> (ParameterID { "decay", 1 }, "Decay (ms)",
                   NormalisableRange<float> (1.0f, 5000.0f, 0.1f, 0.4f), 300.0f));
        l.add (std::make_unique<AudioParameterFloat> (ParameterID { "sustain", 1 }, "Sustain",
                   NormalisableRange<float> (0.0f, 1.0f, 0.001f), 1.0f));
        l.add (std::make_unique<AudioParameterFloat> (ParameterID { "wdepth", 1 }, "Loop shape depth",
                   NormalisableRange<float> (0.0f, 1.0f, 0.001f), 0.0f));
        l.add (std::make_unique<AudioParameterFloat> (ParameterID { "wpeak", 1 }, "Loop shape peak",
                   NormalisableRange<float> (0.0f, 1.0f, 0.001f), 0.5f));
        l.add (std::make_unique<AudioParameterFloat> (ParameterID { "wsmooth", 1 }, "Loop shape smooth",
                   NormalisableRange<float> (0.0f, 1.0f, 0.001f), 0.0f));
        l.add (std::make_unique<AudioParameterFloat> (ParameterID { "xfade", 1 }, "Loop crossfade (%)",
                   NormalisableRange<float> (0.0f, 50.0f, 0.1f), 10.0f));
        l.add (std::make_unique<AudioParameterBool> (ParameterID { "xcurve", 1 }, "Crossfade equal power", false));
        l.add (std::make_unique<AudioParameterBool> (ParameterID { "snap", 1 }, "Loop snap", true));
        l.add (std::make_unique<AudioParameterBool> (ParameterID { "pingpong", 1 }, "Ping-pong loop", false));
        return l;
    }

    const juce::String getName() const override { return "Micro Looper"; }
    bool acceptsMidi() const override { return true; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 2.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}
    bool hasEditor() const override { return true; }
    juce::AudioProcessorEditor* createEditor() override;

    bool isBusesLayoutSupported (const BusesLayout& l) const override
    {
        return l.getMainOutputChannelSet() == juce::AudioChannelSet::stereo()
               || l.getMainOutputChannelSet() == juce::AudioChannelSet::mono();
    }

    void prepareToPlay (double sr, int) override
    {
        hostSr = sr;
        startSm.reset (sr, 0.02);
        startSm.setCurrentAndTargetValue (get ("start"));
        pitchSm.reset (sr, 0.02);
        pitchSm.setCurrentAndTargetValue (get ("pitch"));
        for (auto& v : voices) v.active = false;
    }
    void releaseResources() override {}

    // ---------- carga de samples ----------
    bool loadSample (const juce::File& f)
    {
        std::unique_ptr<juce::AudioFormatReader> r (fm.createReaderFor (f));
        if (r == nullptr || r->lengthInSamples < 4)
            return false;

        const int len = (int) juce::jmin<juce::int64> (r->lengthInSamples, (juce::int64) (r->sampleRate * 60.0));
        auto s = std::make_shared<Sample>();
        s->sr = r->sampleRate;
        s->buf.setSize (juce::jmin (2, (int) r->numChannels), len);
        s->buf.clear();
        r->read (&s->buf, 0, len, 0, true, true);
        for (int l = 0; l < 6; ++l)                        // mipmaps para leer sin aliasing a velocidades altas
        {
            const auto& src = l == 0 ? s->buf : s->mips.back();
            if (src.getNumSamples() < 64) break;
            s->mips.push_back (halveBuffer (src));
        }

        overview.assign (1024, 0.0f);
        const float* d = s->buf.getReadPointer (0);
        for (int b = 0; b < 512; ++b)
        {
            const int a = (int) ((long long) len * b / 512);
            const int z = juce::jmax (a + 1, (int) ((long long) len * (b + 1) / 512));
            const int step = juce::jmax (1, (z - a) / 64);
            float mn = 0.0f, mx = 0.0f;
            for (int i = a; i < z && i < len; i += step) { mn = juce::jmin (mn, d[i]); mx = juce::jmax (mx, d[i]); }
            overview[(size_t) (2 * b)] = mn;
            overview[(size_t) (2 * b + 1)] = mx;
        }

        sampleName = f.getFileName();
        apvts.state.setProperty ("samplePath", f.getFullPathName(), nullptr);
        {
            const juce::SpinLock::ScopedLockType lk (sampleLock);
            sample = s;
        }
        return true;
    }

    std::shared_ptr<const Sample> getSample()
    {
        const juce::SpinLock::ScopedLockType lk (sampleLock);
        return sample;
    }

    float startPercent (int, double, double) { return get ("start"); }

    // 0 = Note pitch, 1 = Rate loop con BPM sync, 2 = Rate loop libre (ms)
    int loopMode() { return get ("mode") < 0.5f ? 0 : (get ("sync") > 0.5f ? 1 : 2); }

    Region computeRegion (int total, double srcSr, double bpm)
    {
        static constexpr double beats[10] = { 16.0, 8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125 };
        const int mode = loopMode();
        const int div = juce::jlimit (0, 9, (int) std::lround (get ("div")));
        const double factor = (get ("trip") > 0.5f ? 2.0 / 3.0 : 1.0) * (get ("dot") > 0.5f ? 1.5 : 1.0);
        const double secs = mode == 1 ? beats[div] * factor * 60.0 / bpm : (double) get ("length") * 0.001;
        // En Sync/Free el pitch NO cambia la velocidad del loop: solo cuanto sample se lee en cada vuelta
        const double srcSecs = mode == 0 ? secs : secs * std::pow (2.0, (double) get ("pitch") / 12.0);
        Region r;
        r.outSecs = secs;
        r.len = juce::jlimit (2, juce::jmax (2, total), (int) std::lround (srcSecs * srcSr));
        r.start = juce::jlimit (0, juce::jmax (0, total - r.len), (int) std::lround ((double) startPercent (total, srcSr, bpm) * 0.01 * total));
        return r;
    }

    // ---------- audio ----------
    void processBlock (juce::AudioBuffer<float>& buf, juce::MidiBuffer& midi) override
    {
        juce::ScopedNoDenormals noDenormals;
        buf.clear();
        hostSr = getSampleRate();

        if (auto* ph = getPlayHead())
            if (auto p = ph->getPosition())
                if (auto b = p->getBpm())
                    lastBpm.store (juce::jmax (20.0, *b));

        {
            // Si la interfaz tiene el candado en este instante, seguimos con el sample anterior.
            // (Antes se ponia en nullptr y TODAS las notas se cortaban de golpe -> clic)
            const juce::SpinLock::ScopedTryLockType lk (sampleLock);
            if (lk.isLocked()) cur = sample;
        }
        if (cur != nullptr && cur->buf.getNumSamples() < 4)
            cur = nullptr;

        if (cur != nullptr)
        {
            reg = computeRegion (cur->buf.getNumSamples(), cur->sr, lastBpm.load());
            modeIdx = loopMode();
            rev = get ("reverse") > 0.5f;
            pingPong = get ("pingpong") > 0.5f;
            snapOn = get ("snap") > 0.5f;
            xfEqualPower = get ("xcurve") > 0.5f;
            xfFrac = juce::jlimit (0.0, 0.5, (double) get ("xfade") * 0.01);
            ++blockId;
            vol = get ("volume");
            startSm.setTargetValue (startPercent (cur->buf.getNumSamples(), cur->sr, lastBpm.load()));
            pitchSm.setTargetValue (get ("pitch"));
            relStep = 1.0 / juce::jmax (1.0, (double) get ("release") * 0.001 * hostSr);
            atkStep = 1.0 / juce::jmax (1.0, (double) get ("attack") * 0.001 * hostSr);
            holdSamples = (int) std::lround ((double) get ("hold") * 0.001 * hostSr);
            sus = get ("sustain");
            winDepth = get ("wdepth");
            winPeak = juce::jlimit (0.001f, 0.999f, get ("wpeak"));
            winSmooth = get ("wsmooth");
            invPeak = 1.0f / winPeak;
            invRest = 1.0f / (1.0f - winPeak);
            decStep = (1.0 - (double) sus) / juce::jmax (1.0, (double) get ("decay") * 0.001 * hostSr);
            stealStep = 1.0 / juce::jmax (1.0, kStealFadeMs * 0.001 * hostSr);
        }

        const int n = buf.getNumSamples();
        int pos = 0;
        for (const auto meta : midi)
        {
            const int t = juce::jlimit (pos, n, meta.samplePosition);
            render (buf, pos, t);
            pos = t;
            handleMidi (meta.getMessage());
        }
        render (buf, pos, n);

        // Protector de salida: transparente hasta 0.9; arriba de eso redondea suave y nunca pasa de 1.0
        // (con acordes o samples fuertes la suma pasaba de 1.0 y el DAW recortaba duro = distorsion)
        for (int ch = 0; ch < buf.getNumChannels(); ++ch)
        {
            float* o = buf.getWritePointer (ch);
            for (int i = 0; i < n; ++i)
            {
                const float a = std::abs (o[i]);
                if (a > 0.9f)
                    o[i] = std::copysign (0.9f + 0.1f * std::tanh ((a - 0.9f) * 10.0f), o[i]);
            }
        }
    }

    void getStateInformation (juce::MemoryBlock& d) override
    {
        if (auto xml = apvts.copyState().createXml())
            copyXmlToBinary (*xml, d);
    }

    void setStateInformation (const void* data, int size) override
    {
        if (auto xml = getXmlFromBinary (data, size))
        {
            apvts.replaceState (juce::ValueTree::fromXml (*xml));
            const auto path = apvts.state.getProperty ("samplePath").toString();
            if (path.isNotEmpty())
                loadSample (juce::File (path));
        }
    }

    float get (const char* id) { return apvts.getRawParameterValue (id)->load(); }

    juce::AudioProcessorValueTreeState apvts;
    std::vector<float> overview;          // min/max por columna (hilo de interfaz)
    juce::String sampleName;
    std::atomic<double> lastBpm { 120.0 };

private:

    void handleMidi (const juce::MidiMessage& m)
    {
        if (m.isNoteOn())
        {
            // Polifonia llena: la voz mas vieja se apaga en kStealFadeMs en vez de cortarse de golpe (clic)
            int sounding = 0;
            Voice* oldest = nullptr;
            for (auto& x : voices)
                if (x.active && x.stage != 5)
                {
                    ++sounding;
                    if (oldest == nullptr || x.age < oldest->age) oldest = &x;
                }
            if (sounding >= kMaxPolyphony && oldest != nullptr)
                oldest->stage = 5;

            Voice* v = nullptr;
            for (auto& x : voices) if (! x.active) { v = &x; break; }
            if (v == nullptr) { v = &voices[0]; for (auto& x : voices) if (x.env < v->env) v = &x; }
            *v = Voice { true, false, m.getNoteNumber(), m.getFloatVelocity(), 0.0f, 0.0, ++ageCounter };
        }
        else if (m.isNoteOff())
        {
            for (auto& x : voices) if (x.active && ! x.released && x.note == m.getNoteNumber()) x.released = true;
        }
        else if (m.isAllNotesOff() || m.isAllSoundOff())
        {
            for (auto& x : voices) x.released = true;
        }
    }

    // Geometria del loop de una voz: largo, velocidad, zona del sample, direccion, snap y fundido
    struct Geo
    {
        double wlen = 2.0, adv = 1.0, scale = 1.0, P = 2.0, st = 0.0, X = 0.0, invX = 0.0, invW = 0.5, snapOff = 0.0;
        bool rev = false, pp = false, useFade = false, fadePre = true;
        int lv0 = 0, lv1 = 0; float lvFrac = 0.0f;                    // nivel de mipmap (anti-aliasing)
    };

    struct Voice { bool active = false, released = false; int note = 0; float vel = 0, env = 0; double pos = 0; juce::uint32 age = 0; int stage = 0, holdCnt = 0;
                   Geo g, gg; double gpos = 0; float gfade = 0; bool hasGeo = false;   // gg/gpos/gfade = loop viejo que se esta apagando
                   double snapOff = 0, snapSt0 = -1.0e9, snapP = -1.0; juce::uint32 snapBlock = 0xffffffffu; };

    // Lectura de una muestra con interpolacion Hermite de 4 puntos (mucho mas limpia que la lineal)
    static inline float hermite (const float* d, int n, double idx)
    {
        const double fl = std::floor (idx);
        const float f = (float) (idx - fl);
        int i = (int) ((juce::int64) fl % n); if (i < 0) i += n;
        const int im = i > 0 ? i - 1 : n - 1, i1 = i + 1 < n ? i + 1 : 0, i2 = i1 + 1 < n ? i1 + 1 : 0;
        const float xm = d[im], x0 = d[i], x1 = d[i1], x2 = d[i2];
        const float c1 = 0.5f * (x1 - xm);
        const float c2 = xm - 2.5f * x0 + 2.0f * x1 - 0.5f * x2;
        const float c3 = 0.5f * (x2 - xm) + 1.5f * (x0 - x1);
        return ((c3 * f + c2) * f + c1) * f + x0;
    }

    // SNAP: busca, cerca de la posicion pedida, el inicio donde el final del loop empalma mejor con el
    // comienzo (formas de onda parecidas). Mantiene el largo, solo mueve el inicio unas pocas muestras.
    double findSnap (double st0, double P) const
    {
        const int total = cur->buf.getNumSamples();
        const int Pi = (int) std::lround (P);
        if (Pi < 16 || Pi >= total) return 0.0;
        const int W = (int) juce::jmin (P * 0.25, 0.005 * cur->sr);
        if (W < 2) return 0.0;
        const int L = juce::jlimit (4, 48, Pi / 8);
        const float* a = cur->buf.getReadPointer (0);
        const float* b = cur->buf.getReadPointer (cur->buf.getNumChannels() > 1 ? 1 : 0);
        const int s0 = (int) std::lround (juce::jlimit (0.0, juce::jmax (0.0, (double) total - P), st0));
        auto cost = [&] (int s) -> double
        {
            if (s - L < 0 || s + Pi + L > total) return 1.0e30;
            double c = 0.0;
            for (int k = -L; k < L; ++k)
            {
                const float dx = (a[s + Pi + k] + b[s + Pi + k]) - (a[s + k] + b[s + k]);
                c += (double) dx * dx;
            }
            return c * (1.0 + 0.5 * std::abs (s - s0) / (double) W);   // preferir lo mas cercano
        };
        const int step = juce::jmax (1, (2 * W) / 96);
        int best = s0; double bc = cost (s0);
        for (int s = s0 - W; s <= s0 + W; s += step) { const double c = cost (s); if (c < bc) { bc = c; best = s; } }
        for (int s = best - step; s <= best + step; ++s)  { const double c = cost (s); if (c < bc) { bc = c; best = s; } }
        if (bc >= 1.0e29) return 0.0;
        return (double) best - st0;
    }

    void render (juce::AudioBuffer<float>& buf, int from, int to)
    {
        if (to <= from) return;
        if (cur == nullptr) { for (auto& v : voices) v.active = false; return; }

        float* o0 = buf.getWritePointer (0);
        float* o1 = buf.getNumChannels() > 1 ? buf.getWritePointer (1) : nullptr;
        const int total = cur->buf.getNumSamples();
        const double loopOut = juce::jmax (2.0, reg.outSecs * hostSr);                                        // modos Rate
        const double noteLen = juce::jlimit (2.0, juce::jmax (2.0, (double) total), reg.outSecs * cur->sr);  // modo Note
        const double fadeOut = kLoopFadeMs * 0.001 * hostSr;
        const float changeStep = (float) (1.0 / juce::jmax (1.0, kChangeFadeMs * 0.001 * hostSr));
        const int maxLv = (int) cur->mips.size();

        // Punteros por nivel de mipmap (0 = sample original; 1.. = versiones filtradas a la mitad)
        const float* lvL[8]; const float* lvR[8]; int lvN[8];
        lvL[0] = cur->buf.getReadPointer (0);
        lvR[0] = cur->buf.getReadPointer (cur->buf.getNumChannels() > 1 ? 1 : 0);
        lvN[0] = total;
        for (int l = 1; l <= maxLv; ++l)
        {
            const auto& m = cur->mips[(size_t) (l - 1)];
            lvL[l] = m.getReadPointer (0);
            lvR[l] = m.getReadPointer (m.getNumChannels() > 1 ? 1 : 0);
            lvN[l] = m.getNumSamples();
        }

        auto tapLv = [&] (int l, double idx, float& L, float& R)
        {
            const double li = idx / (double) (1 << l);
            L = hermite (lvL[l], lvN[l], li);
            R = hermite (lvR[l], lvN[l], li);
        };
        // Lectura anti-aliasing: al leer rapido (pitch alto) se usa la version filtrada del sample
        auto tap = [&] (const Geo& g, double idx, float& L, float& R)
        {
            tapLv (g.lv0, idx, L, R);
            if (g.lvFrac > 0.001f && g.lv1 != g.lv0)
            {
                float l2, r2;
                tapLv (g.lv1, idx, l2, r2);
                L += (l2 - L) * g.lvFrac;
                R += (r2 - R) * g.lvFrac;
            }
        };

        // Completa los valores derivados de una geometria
        auto finishGeo = [&] (Geo& g, double st0)
        {
            g.P = g.wlen * g.scale;                                        // largo real de una vuelta, en muestras del sample
            g.st = juce::jlimit (0.0, juce::jmax (0.0, (double) total - g.P), st0 + g.snapOff);
            g.invW = 1.0 / g.wlen;
            // Fundido en la repeticion: el mayor entre X-FADE (% de la vuelta) y el automatico de kLoopFadeMs
            // (este ultimo nunca pasa del 25 % de la vuelta). En ping-pong no hace falta: no hay salto.
            const double autoX = juce::jmin (g.P * 0.25, fadeOut * g.adv * g.scale);
            g.X = g.pp ? 0.0 : juce::jmin (g.P * 0.5, juce::jmax (autoX, g.P * xfFrac));
            g.useFade = g.X >= 1.0;
            g.fadePre = g.st >= g.X + 1.0 || g.st + g.P + g.X + 1.0 > (double) total;
            g.invX = g.useFade ? 1.0 / g.X : 0.0;
            const double speed = juce::jmax (1.0, g.adv * g.scale);       // muestras del sample por muestra de salida
            const double lev = juce::jlimit (0.0, (double) maxLv, std::log2 (speed));
            g.lv0 = (int) lev;
            g.lv1 = juce::jmin (g.lv0 + 1, maxLv);
            g.lvFrac = (float) (lev - g.lv0);
        };

        // Lee una muestra del loop con la geometria g y avanza la posicion p
        auto readLoop = [&] (const Geo& g, double& p, float& L, float& R, double stRaw)
        {
            const double period = g.pp ? 2.0 * g.wlen : g.wlen;
            if (p >= period) p = std::fmod (p, period);
            double fp = p;                                                 // posicion dentro de una pasada
            if (g.pp && fp > g.wlen) fp = 2.0 * g.wlen - fp;               // ping-pong: vuelta hacia atras
            double q = (g.rev ? g.wlen - fp : fp) * g.scale;
            if (g.pp) q = juce::jmin (q, g.P);
            else if (q >= g.P) q -= g.P;
            if (q < 0.0) q = 0.0;

            const double st = juce::jlimit (0.0, juce::jmax (0.0, (double) total - g.P), stRaw + g.snapOff);
            tap (g, st + q, L, R);
            // Antes de volver al inicio, la salida se funde con el audio que esta justo ANTES del inicio
            // (o, si no hay espacio, con el que sigue DESPUES del final): el final empalma con el comienzo.
            if (g.useFade)
            {
                double t = -1.0, other = 0.0;
                if (g.fadePre) { if (q > g.P - g.X) { t = juce::jmin (1.0, (q - (g.P - g.X)) * g.invX); other = st + q - g.P; } }
                else           { if (q < g.X)       { t = 1.0 - q * g.invX;                              other = st + q + g.P; } }
                if (t >= 0.0)
                {
                    float ol, orr;
                    tap (g, other, ol, orr);
                    if (xfEqualPower)
                    {   // potencia constante: mejor cuando las dos partes son muy distintas
                        const float a = (float) (t * juce::MathConstants<double>::halfPi);
                        const float wo = std::sin (a), wb = std::cos (a);
                        L = L * wb + ol * wo;
                        R = R * wb + orr * wo;
                    }
                    else
                    {   // curva suave (S): mejor cuando las partes se parecen (con SNAP activo)
                        const float w = (float) (t * t * (3.0 - 2.0 * t));
                        L += (ol - L) * w;
                        R += (orr - R) * w;
                    }
                }
            }
            // Forma del loop: ventana de volumen en cada vuelta (opcional, DEPTH)
            if (winDepth > 0.0001f)
            {
                const float xw = juce::jlimit (0.0f, 1.0f, (float) (fp * g.invW));
                const float tri = juce::jlimit (0.0f, 1.0f, xw < winPeak ? xw * invPeak : (1.0f - xw) * invRest);
                const float smo = tri * tri * (3.0f - 2.0f * tri);
                const float gw = 1.0f - winDepth * (1.0f - (tri + winSmooth * (smo - tri)));
                L *= gw; R *= gw;
            }
            p += g.adv;
            if (p >= period) { p -= period; if (p >= period) p = std::fmod (p, period); }
        };

        for (int c = from; c < to; c += 32)
        {
            const int e = juce::jmin (c + 32, to);
            // POSITION se calcula muestra por muestra (fraccional): al moverla la zona se desliza sin saltos
            std::array<double, 32> stArr;
            for (int k = 0; k < e - c; ++k) stArr[(size_t) k] = (double) startSm.getNextValue() * 0.01 * total;
            const double st0 = stArr[(size_t) (e - c - 1)];
            const float pt = pitchSm.skip (e - c);

            for (auto& v : voices)
            {
                if (! v.active) continue;

                Geo tgt;
                double hz = 0.0;
                tgt.rev = rev; tgt.pp = pingPong;
                if (modeIdx == 0)
                {   // Note pitch: la nota ES la velocidad del loop (el tono)
                    hz = 440.0 * std::pow (2.0, (v.note - 69 + pt) / 12.0);
                    tgt.wlen = noteLen; tgt.scale = 1.0;
                }
                else
                {   // Sync / Free: la velocidad del loop es fija, el pitch solo cambia el contenido
                    tgt.wlen = loopOut;
                    tgt.scale = (cur->sr / hostSr) * std::pow (2.0, (v.note - 60 + pt) / 12.0);
                }
                // en ping-pong (modo Note) ida+vuelta = un ciclo, asi la nota no baja una octava
                auto advFor = [&] (const Geo& g) { return modeIdx == 0 ? g.wlen * hz / hostSr * (g.pp ? 2.0 : 1.0) : 1.0; };
                tgt.adv = advFor (tgt);

                // SNAP (se recalcula como maximo una vez por bloque y solo si cambio la zona)
                if (snapOn && ! pingPong)
                {
                    const double P = tgt.wlen * tgt.scale;
                    if (v.snapBlock != blockId && (std::abs (st0 - v.snapSt0) > 0.5 || std::abs (P - v.snapP) > 0.5))
                    {
                        v.snapOff = findSnap (st0, P);
                        v.snapSt0 = st0; v.snapP = P; v.snapBlock = blockId;
                    }
                }
                else { v.snapOff = 0.0; v.snapSt0 = -1.0e9; }
                tgt.snapOff = v.snapOff;
                finishGeo (tgt, st0);

                // Cambio de largo, pitch, direccion o snap: en vez de saltar, la voz hace un fundido cruzado
                // de kChangeFadeMs entre el loop viejo y el nuevo. Si llega otro cambio durante el fundido,
                // se aplica apenas termine (asi nunca hay un corte brusco).
                if (! v.hasGeo) { v.g = tgt; v.hasGeo = true; }
                else
                {
                    const bool changed = std::abs (tgt.wlen - v.g.wlen) > 1.0e-6 * v.g.wlen
                                      || std::abs (tgt.scale - v.g.scale) > 1.0e-6 * v.g.scale
                                      || std::abs (tgt.snapOff - v.g.snapOff) > 0.25
                                      || tgt.rev != v.g.rev || tgt.pp != v.g.pp
                                      || tgt.fadePre != v.g.fadePre;
                    if (! changed)            v.g = tgt;
                    else if (v.gfade <= 0.0f) { v.gg = v.g; v.gpos = v.pos; v.gfade = 1.0f; v.g = tgt; }
                    else                      { Geo k = v.g; k.adv = advFor (k); finishGeo (k, st0); v.g = k; }
                }

                for (int i = c; i < e; ++i)
                {
                    // Envolvente: Attack > Hold > Decay > Sustain > Release (+ 5 = corte rapido de voz robada)
                    if (v.released && v.stage < 4) v.stage = 4;
                    if (v.stage == 0)      { v.env += (float) atkStep; if (v.env >= 1.0f) { v.env = 1.0f; v.holdCnt = 0; v.stage = holdSamples > 0 ? 1 : 2; } }
                    else if (v.stage == 1) { if (++v.holdCnt >= holdSamples) v.stage = 2; }
                    else if (v.stage == 2) { v.env -= (float) decStep; if (v.env <= sus) { v.env = sus; v.stage = 3; } }
                    else if (v.stage == 3) { v.env = sus; }
                    else if (v.stage == 4) { v.env -= (float) relStep; if (v.env <= 0.0f) { v.active = false; break; } }
                    else                   { v.env -= (float) stealStep; if (v.env <= 0.0f) { v.active = false; break; } }

                    float sl, sr;
                    readLoop (v.g, v.pos, sl, sr, stArr[(size_t) (i - c)]);
                    if (v.gfade > 0.0f)
                    {
                        float gl, gr;
                        readLoop (v.gg, v.gpos, gl, gr, stArr[(size_t) (i - c)]);
                        const float w = v.gfade * v.gfade * (3.0f - 2.0f * v.gfade);
                        sl += (gl - sl) * w;
                        sr += (gr - sr) * w;
                        v.gfade -= changeStep;
                    }

                    const float g = v.vel * v.env * vol;
                    const float l = sl * g;
                    const float r = sr * g;
                    if (o1 != nullptr) { o0[i] += l; o1[i] += r; }
                    else o0[i] += 0.5f * (l + r);
                }
            }
        }
    }

    juce::SmoothedValue<float> startSm, pitchSm;
    juce::AudioFormatManager fm;
    juce::SpinLock sampleLock;
    std::shared_ptr<const Sample> sample, cur;
    static constexpr double kLoopFadeMs = 3.0;   // fundido automatico en cada repeticion del loop
    static constexpr double kStealFadeMs = 3.0;  // fundido al robar una voz (polifonia llena)
    static constexpr double kChangeFadeMs = 12.0; // fundido cruzado al cambiar RATE/LENGTH/pitch/modo
    static constexpr int kMaxPolyphony = 8;
    std::array<Voice, kMaxPolyphony * 2> voices; // espacio extra para las voces que se estan apagando
    juce::uint32 ageCounter = 0;
    Region reg;
    int modeIdx = 0;
    bool rev = false, pingPong = false, snapOn = true, xfEqualPower = false;
    double xfFrac = 0.1;
    juce::uint32 blockId = 0;
    float vol = 0.7f;
    double relStep = 0.001, atkStep = 0.01, decStep = 0.001, stealStep = 0.01, hostSr = 44100.0;
    float sus = 1.0f, winDepth = 1.0f, winPeak = 0.5f, winSmooth = 0.0f, invPeak = 2.0f, invRest = 2.0f;
    int holdSamples = 0;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (MicroLooper)
};

// ============================ INTERFAZ ============================
class MicroLooperEditor final : public juce::AudioProcessorEditor,
                                public juce::FileDragAndDropTarget,
                                private juce::Timer
{
public:
    explicit MicroLooperEditor (MicroLooper& p) : juce::AudioProcessorEditor (p), proc (p)
    {
        setSize (560, 704);
        setOpaque (true);

        loadBtn.setButtonText ("LOAD SAMPLE");
        loadBtn.setColour (juce::TextButton::buttonColourId, accent);
        loadBtn.setColour (juce::TextButton::textColourOffId, juce::Colours::black);
        loadBtn.onClick = [this]
        {
            chooser = std::make_unique<juce::FileChooser> ("Select a sample", juce::File(), "*.wav;*.aif;*.aiff;*.flac;*.mp3;*.ogg");
            juce::Component::SafePointer<MicroLooperEditor> sp (this);
            chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                                  [sp] (const juce::FileChooser& fc)
                                  {
                                      const auto f = fc.getResult();
                                      if (sp != nullptr && f.existsAsFile()) sp->proc.loadSample (f);
                                  });
        };
        addAndMakeVisible (loadBtn);

        auto styleToggle = [this] (juce::TextButton& b, const juce::String& t)
        {
            b.setButtonText (t);
            b.setClickingTogglesState (true);
            b.setColour (juce::TextButton::buttonColourId, juce::Colour (0xff262b36));
            b.setColour (juce::TextButton::buttonOnColourId, accent);
            b.setColour (juce::TextButton::textColourOffId, juce::Colours::lightgrey);
            b.setColour (juce::TextButton::textColourOnId, juce::Colours::black);
            addAndMakeVisible (b);
        };
        styleToggle (bpmBtn, "BPM");
        styleToggle (tripBtn, "TRIP");
        styleToggle (dotBtn, "DOT");
        styleToggle (revBtn, "REVERSE");
        styleToggle (ppBtn, "PING-PONG");
        styleToggle (snapBtn, "SNAP");
        styleToggle (eqpBtn, "EQ POWER");
        snapBtn.setTooltip ("Ajusta el inicio del loop al punto donde la onda empalma mejor");
        eqpBtn.setTooltip ("Curva del fundido: potencia constante (para partes distintas)");
        // TRIP y DOT no pueden estar activos a la vez
        tripBtn.onClick = [this] { if (tripBtn.getToggleState()) dotBtn.setToggleState (false, juce::sendNotification); };
        dotBtn.onClick  = [this] { if (dotBtn.getToggleState()) tripBtn.setToggleState (false, juce::sendNotification); };

        if (auto* c = dynamic_cast<juce::AudioParameterChoice*> (proc.apvts.getParameter ("mode")))
            modeBox.addItemList (c->choices, 1);
        divParam = dynamic_cast<juce::AudioParameterChoice*> (proc.apvts.getParameter ("div"));
        addAndMakeVisible (modeBox);

        setupKnob (rateKnob, rateLabel, "RATE");
        // RATE tiene solo 10 pasos: con la sensibilidad normal habia que arrastrar ~25 px por paso y la
        // perilla se sentia dura/trabada. Ahora cada paso son ~9 px, la rueda del mouse avanza de a un paso
        // y doble clic vuelve a 1/4.
        rateKnob.setMouseDragSensitivity (90);
        rateKnob.setScrollWheelEnabled (true);
        rateKnob.setDoubleClickReturnValue (true, 4.0);
        setupKnob (lenKnob, lenLabel, "LENGTH");
        setupKnob (startKnob, startLabel, "POSITION");
        setupKnob (pitchKnob, pitchLabel, "PITCH");
        setupKnob (depthKnob, depthLabel, "DEPTH");
        setupKnob (smoothKnob, smoothLabel, "SMOOTH");
        setupKnob (xfKnob, xfLabel, "X-FADE");
        xfKnob.setTextValueSuffix (" %");
        setupKnob (atkKnob, atkLabel, "ATTACK");
        setupKnob (holdKnob, holdLabel, "HOLD");
        setupKnob (decKnob, decLabel, "DECAY");
        setupKnob (susKnob, susLabel, "SUSTAIN");
        atkKnob.setTextValueSuffix (" ms");
        holdKnob.setTextValueSuffix (" ms");
        decKnob.setTextValueSuffix (" ms");
        setupKnob (relKnob, relLabel, "RELEASE");
        setupKnob (volKnob, volLabel, "VOLUME");
        lenKnob.setTextValueSuffix (" ms");
        startKnob.setTextValueSuffix (" %");
        relKnob.setTextValueSuffix (" ms");
        pitchKnob.setTextValueSuffix (" st");

        using A = juce::AudioProcessorValueTreeState;
        revAtt   = std::make_unique<A::ButtonAttachment> (proc.apvts, "reverse", revBtn);
        bpmAtt   = std::make_unique<A::ButtonAttachment> (proc.apvts, "sync", bpmBtn);
        tripAtt  = std::make_unique<A::ButtonAttachment> (proc.apvts, "trip", tripBtn);
        dotAtt   = std::make_unique<A::ButtonAttachment> (proc.apvts, "dot", dotBtn);
        ppAtt    = std::make_unique<A::ButtonAttachment> (proc.apvts, "pingpong", ppBtn);
        snapAtt  = std::make_unique<A::ButtonAttachment> (proc.apvts, "snap", snapBtn);
        eqpAtt   = std::make_unique<A::ButtonAttachment> (proc.apvts, "xcurve", eqpBtn);
        xfAtt    = std::make_unique<A::SliderAttachment> (proc.apvts, "xfade", xfKnob);
        modeAtt  = std::make_unique<A::ComboBoxAttachment> (proc.apvts, "mode", modeBox);
        rateAtt  = std::make_unique<A::SliderAttachment> (proc.apvts, "div", rateKnob);
        lenAtt   = std::make_unique<A::SliderAttachment> (proc.apvts, "length", lenKnob);
        startAtt = std::make_unique<A::SliderAttachment> (proc.apvts, "start", startKnob);
        relAtt   = std::make_unique<A::SliderAttachment> (proc.apvts, "release", relKnob);
        volAtt   = std::make_unique<A::SliderAttachment> (proc.apvts, "volume", volKnob);
        pitchAtt = std::make_unique<A::SliderAttachment> (proc.apvts, "pitch", pitchKnob);
        depthAtt = std::make_unique<A::SliderAttachment> (proc.apvts, "wdepth", depthKnob);
        smoothAtt = std::make_unique<A::SliderAttachment> (proc.apvts, "wsmooth", smoothKnob);
        atkAtt   = std::make_unique<A::SliderAttachment> (proc.apvts, "attack", atkKnob);
        holdAtt  = std::make_unique<A::SliderAttachment> (proc.apvts, "hold", holdKnob);
        decAtt   = std::make_unique<A::SliderAttachment> (proc.apvts, "decay", decKnob);
        susAtt   = std::make_unique<A::SliderAttachment> (proc.apvts, "sustain", susKnob);

        startTimerHz (30);
    }

    ~MicroLooperEditor() override { stopTimer(); }

    bool isInterestedInFileDrag (const juce::StringArray& f) override { return f.size() > 0; }
    void filesDropped (const juce::StringArray& f, int, int) override { proc.loadSample (juce::File (f[0])); }

    void mouseDown (const juce::MouseEvent& e) override
    {
        if (cur != nullptr && overviewRect.contains (e.getPosition()))
        {
            dragging = true;
            if (auto* p = proc.apvts.getParameter ("start")) p->beginChangeGesture();
            setPositionFromX (e.x);
        }
        else if (shapeRect.contains (e.getPosition()))
        {
            draggingShape = true;
            if (auto* p = proc.apvts.getParameter ("wpeak")) p->beginChangeGesture();
            setPeakFromX (e.x);
        }
    }
    void mouseDrag (const juce::MouseEvent& e) override
    {
        if (dragging) setPositionFromX (e.x);
        else if (draggingShape) setPeakFromX (e.x);
    }
    void mouseUp (const juce::MouseEvent&) override
    {
        if (dragging)
        {
            dragging = false;
            if (auto* p = proc.apvts.getParameter ("start")) p->endChangeGesture();
        }
        if (draggingShape)
        {
            draggingShape = false;
            if (auto* p = proc.apvts.getParameter ("wpeak")) p->endChangeGesture();
        }
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff14161c));
        g.setColour (juce::Colours::white);
        g.setFont (22.0f);
        g.drawText ("MICRO LOOPER", 20, 8, 300, 28, juce::Justification::centredLeft);
        g.setColour (juce::Colours::grey);
        g.setFont (13.0f);
        g.drawText (proc.sampleName.isEmpty() ? "No sample loaded" : proc.sampleName, 20, 34, 360, 18, juce::Justification::centredLeft);

        // Panel 1: sample completo + zona del loop
        const auto r1 = overviewRect.toFloat();
        g.setColour (juce::Colour (0xff1c2029));
        g.fillRoundedRectangle (r1, 8.0f);
        if (cur == nullptr)
        {
            g.setColour (juce::Colours::grey);
            g.setFont (14.0f);
            g.drawText ("Drop an audio file here or press LOAD SAMPLE", overviewRect, juce::Justification::centred);
        }
        else
        {
            g.setColour (juce::Colour (0xff5b6270));
            g.fillPath (overviewPath);
            const float total = (float) cur->buf.getNumSamples();
            const float x0 = r1.getX() + r1.getWidth() * reg.start / total;
            const float w = juce::jmax (2.0f, r1.getWidth() * reg.len / total);
            g.setColour (accent.withAlpha (0.35f));
            g.fillRect (x0, r1.getY(), w, r1.getHeight());
            g.setColour (accent);
            g.drawRect (x0, r1.getY(), w, r1.getHeight(), 1.0f);
            g.setColour (juce::Colours::grey);
            g.setFont (12.0f);
            g.drawText ("DRAG TO SCAN", overviewRect.reduced (8, 4), juce::Justification::topRight);
        }

        // Panel 2: ciclo que se repite
        const auto r2 = sliceRect.toFloat();
        g.setColour (juce::Colour (0xff1c2029));
        g.fillRoundedRectangle (r2, 8.0f);
        g.setColour (juce::Colour (0xff2e3442));
        g.drawLine (r2.getX(), r2.getCentreY(), r2.getRight(), r2.getCentreY());
        if (cur != nullptr)
        {
            g.setColour (accent);
            g.fillPath (slicePath);
        }
        g.setColour (juce::Colours::grey);
        g.setFont (13.0f);
        g.drawText (juce::String ("LOOPED SLICE") + (proc.get ("pingpong") > 0.5f ? " (ping-pong)" : "") + (proc.get ("reverse") > 0.5f ? " (reverse)" : ""), sliceRect.reduced (10, 6), juce::Justification::topLeft);
        g.setColour (juce::Colours::white.withAlpha (0.85f));
        g.setFont (14.0f);
        g.drawText (info, sliceRect.reduced (10, 6), juce::Justification::topRight);

        // Forma del loop (como el LFO del Serum): ventana de volumen en cada vuelta del loop
        {
            const auto r4 = shapeRect.toFloat();
            g.setColour (juce::Colour (0xff1c2029));
            g.fillRoundedRectangle (r4, 8.0f);
            const float depth = proc.get ("wdepth"), smo = proc.get ("wsmooth");
            const float peak = juce::jlimit (0.001f, 0.999f, proc.get ("wpeak"));
            const auto box = r4.reduced (14.0f, 18.0f);
            juce::Path sp;
            for (int i = 0; i <= 96; ++i)
            {
                const float x = (float) i / 96.0f;
                const float tri = x < peak ? x / peak : (1.0f - x) / (1.0f - peak);
                const float sm = tri * tri * (3.0f - 2.0f * tri);
                const float gw = 1.0f - depth * (1.0f - (tri + smo * (sm - tri)));
                const float px = box.getX() + box.getWidth() * x, py = box.getBottom() - box.getHeight() * gw;
                if (i == 0) sp.startNewSubPath (px, py); else sp.lineTo (px, py);
            }
            juce::Path fp (sp);
            fp.lineTo (box.getRight(), box.getBottom());
            fp.lineTo (box.getX(), box.getBottom());
            fp.closeSubPath();
            g.setColour (blue.withAlpha (0.18f));
            g.fillPath (fp);
            g.setColour (blue);
            g.strokePath (sp, juce::PathStrokeType (2.0f));
            g.setColour (juce::Colours::white);
            g.fillEllipse (box.getX() + box.getWidth() * peak - 5.0f, box.getY() - 5.0f, 10.0f, 10.0f);
            g.setColour (juce::Colours::grey);
            g.setFont (12.0f);
            g.drawText ("LOOP SHAPE (drag)", shapeRect.reduced (10, 4), juce::Justification::topLeft);
        }

        // Grafica de la envolvente
        const auto r3 = envRect.toFloat();
        g.setColour (juce::Colour (0xff1c2029));
        g.fillRoundedRectangle (r3, 8.0f);
        {
            const double a = proc.get ("attack"), h = proc.get ("hold"), d = proc.get ("decay"), r = proc.get ("release");
            const float susv = proc.get ("sustain");
            const double wa = std::pow (a + 1.0, 0.35), wh = std::pow (h + 1.0, 0.35), wd = std::pow (d + 1.0, 0.35);
            const double ws = 3.0, wr = std::pow (r + 1.0, 0.35);
            const double tot = wa + wh + wd + ws + wr;
            const auto box = r3.reduced (8.0f, 10.0f);
            auto X = [&] (double w) { return box.getX() + box.getWidth() * (float) (w / tot); };
            const float yb = box.getBottom(), yt = box.getY(), ys = yb - (yb - yt) * susv;
            juce::Path path;
            path.startNewSubPath (box.getX(), yb);
            path.lineTo (X (wa), yt);
            path.lineTo (X (wa + wh), yt);
            path.lineTo (X (wa + wh + wd), ys);
            path.lineTo (X (wa + wh + wd + ws), ys);
            path.lineTo (X (tot), yb);
            juce::Path fillPath (path);
            fillPath.closeSubPath();
            g.setColour (accent.withAlpha (0.25f));
            g.fillPath (fillPath);
            g.setColour (accent);
            g.strokePath (path, juce::PathStrokeType (2.0f));
        }
    }

    void resized() override
    {
        loadBtn.setBounds (400, 10, 140, 28);
        overviewRect = { 20, 60, 520, 70 };
        sliceRect = { 20, 138, 520, 110 };
        modeBox.setBounds (20, 262, 120, 30);
        bpmBtn.setBounds (148, 262, 62, 30);
        tripBtn.setBounds (214, 262, 58, 30);
        dotBtn.setBounds (276, 262, 52, 30);
        revBtn.setBounds (334, 262, 96, 30);
        ppBtn.setBounds (436, 262, 104, 30);

        envRect = { 440, 306, 100, 108 };
        shapeRect = { 20, 552, 200, 100 };
        xfLabel.setBounds (228, 552, 104, 16);
        xfKnob.setBounds (228, 568, 104, 92);
        snapBtn.setBounds (228, 666, 100, 26);
        eqpBtn.setBounds (332, 666, 100, 26);
        depthLabel.setBounds (332, 552, 104, 16);
        depthKnob.setBounds (332, 568, 104, 92);
        smoothLabel.setBounds (436, 552, 104, 16);
        smoothKnob.setBounds (436, 568, 104, 92);
        const int xs[5] = { 20, 124, 228, 332, 436 };
        juce::Slider* k1[4] = { &rateKnob, &startKnob, &pitchKnob, &volKnob };
        juce::Label* l1[4] = { &rateLabel, &startLabel, &pitchLabel, &volLabel };
        for (int i = 0; i < 4; ++i)
        {
            l1[i]->setBounds (xs[i], 306, 104, 16);
            k1[i]->setBounds (xs[i], 322, 104, 92);
        }
        lenLabel.setBounds (xs[0], 306, 104, 16);   // LENGTH ocupa el lugar de RATE
        lenKnob.setBounds (xs[0], 322, 104, 92);

        // fila de la envolvente
        juce::Slider* k2[5] = { &atkKnob, &holdKnob, &decKnob, &susKnob, &relKnob };
        juce::Label* l2[5] = { &atkLabel, &holdLabel, &decLabel, &susLabel, &relLabel };
        for (int i = 0; i < 5; ++i)
        {
            l2[i]->setBounds (xs[i], 426, 104, 16);
            k2[i]->setBounds (xs[i], 442, 104, 92);
        }
    }

private:
    void setPeakFromX (int x)
    {
        const float v = juce::jlimit (0.02f, 0.98f, (float) (x - shapeRect.getX() - 14) / (float) (shapeRect.getWidth() - 28));
        if (auto* p = proc.apvts.getParameter ("wpeak")) p->setValueNotifyingHost (p->convertTo0to1 (v));
    }

    void setPositionFromX (int x)
    {
        const float pct = juce::jlimit (0.0f, 100.0f, (float) (x - overviewRect.getX()) * 100.0f / (float) overviewRect.getWidth());
        if (auto* p = proc.apvts.getParameter ("start")) p->setValueNotifyingHost (p->convertTo0to1 (pct));
    }

    void rebuildOverview()
    {
        overviewPath.clear();
        const auto& ov = proc.overview;
        if (ov.size() < 1024) return;
        float peak = 0.001f;
        for (auto v : ov) peak = juce::jmax (peak, std::abs (v));
        const auto r = overviewRect.toFloat();
        const float sc = 0.9f * r.getHeight() * 0.5f / peak, cw = r.getWidth() / 512.0f;
        for (int b = 0; b < 512; ++b)
        {
            const float x = r.getX() + (b + 0.5f) * cw, y = r.getCentreY() - ov[(size_t) (2 * b + 1)] * sc;
            if (b == 0) overviewPath.startNewSubPath (x, y); else overviewPath.lineTo (x, y);
        }
        for (int b = 511; b >= 0; --b)
            overviewPath.lineTo (r.getX() + (b + 0.5f) * cw, r.getCentreY() - ov[(size_t) (2 * b)] * sc + 1.0f);
        overviewPath.closeSubPath();
    }

    void rebuildSlice (bool rev)
    {
        slicePath.clear();
        if (cur == nullptr) return;
        const int total = cur->buf.getNumSamples();
        const float* d = cur->buf.getReadPointer (0);
        std::array<float, 512> pk {};
        float peak = 0.0001f;
        for (int b = 0; b < 256; ++b)
        {
            const int bb = rev ? 255 - b : b;
            const int a = reg.start + (int) ((long long) reg.len * bb / 256);
            const int z = juce::jmax (a + 1, reg.start + (int) ((long long) reg.len * (bb + 1) / 256));
            const int step = juce::jmax (1, (z - a) / 32);
            float mn = 0.0f, mx = 0.0f;
            for (int i = a; i < z && i < total; i += step) { mn = juce::jmin (mn, d[i]); mx = juce::jmax (mx, d[i]); }
            pk[(size_t) (2 * b)] = mn;
            pk[(size_t) (2 * b + 1)] = mx;
            peak = juce::jmax (peak, std::abs (mn), std::abs (mx));
        }
        const auto r = sliceRect.toFloat();
        const float sc = 0.9f * r.getHeight() * 0.5f / peak, cw = r.getWidth() / 256.0f;
        for (int b = 0; b < 256; ++b)
        {
            const float x = r.getX() + (b + 0.5f) * cw, y = r.getCentreY() - pk[(size_t) (2 * b + 1)] * sc;
            if (b == 0) slicePath.startNewSubPath (x, y); else slicePath.lineTo (x, y);
        }
        for (int b = 255; b >= 0; --b)
            slicePath.lineTo (r.getX() + (b + 0.5f) * cw, r.getCentreY() - pk[(size_t) (2 * b)] * sc + 1.0f);
        slicePath.closeSubPath();
    }

    // Solo se repinta lo que cambio (antes se repintaba toda la ventana 30 veces por segundo)
    void timerCallback() override
    {
        cur = proc.getSample();
        const int mode = proc.loopMode();
        bool fullRepaint = false;
        if (cur.get() != lastCur)
        {
            lastCur = cur.get();
            rebuildOverview();
            lastKey = { -1, -1, -1 };
            fullRepaint = true;
        }

        juce::String newInfo;
        if (cur != nullptr)
        {
            reg = proc.computeRegion (cur->buf.getNumSamples(), cur->sr, proc.lastBpm.load());
            const bool rev = proc.get ("reverse") > 0.5f;
            const std::array<int, 3> key { reg.start, reg.len, rev ? 1 : 0 };
            if (key != lastKey)
            {
                lastKey = key;
                rebuildSlice (rev);
                repaint (sliceRect);
                repaint (overviewRect);
            }
            const double ms = reg.outSecs * 1000.0;
            const juce::String msTxt = juce::String (ms, ms < 10.0 ? 2 : 1) + " ms";
            if (mode == 0)
                newInfo = msTxt + "   pitch = MIDI note";
            else if (mode == 1)
            {
                juce::String d2 = divParam != nullptr ? divParam->getCurrentChoiceName() : juce::String();
                if (proc.get ("trip") > 0.5f) d2 << "T"; else if (proc.get ("dot") > 0.5f) d2 << ".";
                newInfo = d2 + "   " + msTxt;
            }
            else
            {
                newInfo = msTxt;
                if (ms < 125.0) newInfo << "   " << juce::String (1000.0 / ms, 1) << " Hz   " << noteName (1000.0 / ms);
            }
        }
        else
            slicePath.clear();
        if (newInfo != info) { info = newInfo; repaint (sliceRect); }

        rateKnob.setVisible (mode == 1);
        rateLabel.setVisible (mode == 1);
        lenKnob.setVisible (mode != 1);
        lenLabel.setVisible (mode != 1);
        bpmBtn.setAlpha (mode == 0 ? 0.4f : 1.0f);
        tripBtn.setAlpha (mode == 1 ? 1.0f : 0.4f);
        dotBtn.setAlpha (mode == 1 ? 1.0f : 0.4f);

        const std::array<float, 5> env { proc.get ("attack"), proc.get ("hold"), proc.get ("decay"), proc.get ("sustain"), proc.get ("release") };
        if (env != lastEnv) { lastEnv = env; repaint (envRect); }
        const std::array<float, 3> shp { proc.get ("wdepth"), proc.get ("wpeak"), proc.get ("wsmooth") };
        if (shp != lastShape) { lastShape = shp; repaint (shapeRect); }
        if (fullRepaint) repaint();
    }

    void setupKnob (juce::Slider& s, juce::Label& l, const juce::String& text)
    {
        s.setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
        s.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 80, 18);
        s.setColour (juce::Slider::rotarySliderFillColourId, accent);
        s.setColour (juce::Slider::rotarySliderOutlineColourId, juce::Colour (0xff2e3442));
        s.setColour (juce::Slider::thumbColourId, juce::Colours::white);
        l.setText (text, juce::dontSendNotification);
        l.setJustificationType (juce::Justification::centred);
        l.setColour (juce::Label::textColourId, juce::Colours::grey);
        addAndMakeVisible (s);
        addAndMakeVisible (l);
    }

    static juce::String noteName (double hz)
    {
        if (hz < 8.0) return {};
        static const char* nm[] = { "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B" };
        const int n = (int) std::lround (69.0 + 12.0 * std::log2 (hz / 440.0));
        return juce::String (nm[((n % 12) + 12) % 12]) + juce::String (n / 12 - 1);
    }

    MicroLooper& proc;
    const juce::Colour accent { 0xffff7a1a };
    const juce::Colour blue { 0xff3aa0ff };
    juce::Rectangle<int> overviewRect, sliceRect, envRect, shapeRect;
    std::shared_ptr<const Sample> cur;
    Region reg;
    juce::Path overviewPath, slicePath;
    const Sample* lastCur = nullptr;
    std::array<int, 3> lastKey { -1, -1, -1 };
    std::array<float, 5> lastEnv {};
    std::array<float, 3> lastShape {};
    juce::String info;
    bool dragging = false, draggingShape = false;
    juce::AudioParameterChoice* divParam = nullptr;
    std::unique_ptr<juce::FileChooser> chooser;

    juce::TextButton loadBtn, revBtn, bpmBtn, tripBtn, dotBtn, ppBtn, snapBtn, eqpBtn;
    juce::Slider xfKnob;
    juce::Label xfLabel;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> ppAtt, snapAtt, eqpAtt;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> xfAtt;
    juce::ComboBox modeBox;
    juce::Slider rateKnob, lenKnob, startKnob, pitchKnob, relKnob, volKnob, atkKnob, holdKnob, decKnob, susKnob, depthKnob, smoothKnob;
    juce::Label rateLabel, lenLabel, startLabel, pitchLabel, relLabel, volLabel, atkLabel, holdLabel, decLabel, susLabel, depthLabel, smoothLabel;

    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> revAtt, bpmAtt, tripAtt, dotAtt;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> modeAtt;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> rateAtt, lenAtt, startAtt, pitchAtt, relAtt, volAtt, atkAtt, holdAtt, decAtt, susAtt, depthAtt, smoothAtt;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (MicroLooperEditor)
};

juce::AudioProcessorEditor* MicroLooper::createEditor() { return new MicroLooperEditor (*this); }

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new MicroLooper(); }
