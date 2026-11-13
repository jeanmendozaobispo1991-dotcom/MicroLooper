#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_audio_formats/juce_audio_formats.h>
#include <array>
#include <atomic>
#include <cmath>
#include <memory>

// Micro Looper (sampler): carga cualquier sample, repite un fragmento (slice) en bucle
// y lo toca con MIDI. Con slices de pocos ms el bucle se vuelve un tono (sierra).

struct Sample { juce::AudioBuffer<float> buf; double sr = 44100.0; };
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
                   StringArray { "Note pitch", "Sync BPM", "Free" }, 0));
        l.add (std::make_unique<AudioParameterChoice> (ParameterID { "div", 1 }, "Division",
                   StringArray { "1/2", "1/4", "1/6", "1/8", "1/12", "1/16", "1/24", "1/32", "1/48", "1/64" }, 5));
        l.add (std::make_unique<AudioParameterFloat> (ParameterID { "length", 1 }, "Loop length (ms)",

                   NormalisableRange<float> (0.05f, 500.0f, 0.01f, 0.3f), 10.0f));
        l.add (std::make_unique<AudioParameterFloat> (ParameterID { "start", 1 }, "Position (%)",
                   NormalisableRange<float> (0.0f, 100.0f, 0.001f), 0.0f));
        l.add (std::make_unique<AudioParameterBool> (ParameterID { "reverse", 1 }, "Reverse", false));
        l.add (std::make_unique<AudioParameterFloat> (ParameterID { "release", 1 }, "Release (ms)",
                   NormalisableRange<float> (5.0f, 2000.0f, 1.0f, 0.4f), 80.0f));
        l.add (std::make_unique<AudioParameterFloat> (ParameterID { "volume", 1 }, "Volume",
                   NormalisableRange<float> (0.0f, 1.0f, 0.001f), 0.7f));
        l.add (std::make_unique<AudioParameterFloat> (ParameterID { "bar", 1 }, "Bar",
                   NormalisableRange<float> (0.0f, 64.0f, 0.001f), 0.0f));
        l.add (std::make_unique<AudioParameterBool> (ParameterID { "barsnap", 1 }, "Snap to bars", false));
        l.add (std::make_unique<AudioParameterFloat> (ParameterID { "pitch", 1 }, "Pitch (semitones)",
                   NormalisableRange<float> (-24.0f, 24.0f, 0.01f), 0.0f));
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

    // Posicion de inicio en %: POSITION + saltos de compas enteros (4 tiempos al tempo del DAW)
    float startPercent (int total, double srcSr, double bpm)
    {
        const double barSamples = 4.0 * 60.0 / bpm * srcSr;
        const double pct = (double) get ("start") + (double) (get ("barsnap") > 0.5f ? std::round (get ("bar")) : get ("bar")) * barSamples * 100.0 / juce::jmax (1, total);
        return (float) juce::jlimit (0.0, 100.0, pct);
    }

    Region computeRegion (int total, double srcSr, double bpm)

    {
        static constexpr int dens[10] = { 2, 4, 6, 8, 12, 16, 24, 32, 48, 64 };
        const int mode = (int) std::lround (get ("mode"));
        const int div = juce::jlimit (0, 9, (int) std::lround (get ("div")));
        const double secs = mode == 1 ? (4.0 / dens[div]) * 60.0 / bpm : (double) get ("length") * 0.001;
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
            const juce::SpinLock::ScopedTryLockType lk (sampleLock);
            cur = lk.isLocked() ? sample : nullptr;
        }
        if (cur != nullptr && cur->buf.getNumSamples() < 4)
            cur = nullptr;


        if (cur != nullptr)
        {
            reg = computeRegion (cur->buf.getNumSamples(), cur->sr, lastBpm.load());
            modeIdx = (int) std::lround (get ("mode"));
            rev = get ("reverse") > 0.5f;
            vol = get ("volume");
            startSm.setTargetValue (startPercent (cur->buf.getNumSamples(), cur->sr, lastBpm.load()));
            pitchSm.setTargetValue (get ("pitch"));
            relStep = 1.0 / juce::jmax (1.0, (double) get ("release") * 0.001 * hostSr);
            atkStep = 1.0 / (0.002 * hostSr);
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
