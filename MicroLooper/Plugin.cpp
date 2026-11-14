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
                   NormalisableRange<float> (0.0f, 1.0f, 0.0001f), 0.0f));
        l.add (std::make_unique<AudioParameterFloat> (ParameterID { "sbpm", 1 }, "Sample BPM (0 = auto)",
                   NormalisableRange<float> (0.0f, 300.0f, 0.1f), 0.0f));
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

    // Muestras por compas (4 tiempos). Si Sample BPM es 0 se usa el tempo del DAW.
    double barSamplesFor (double srcSr, double bpm)
    {
        const double sb = (double) get ("sbpm");
        return 4.0 * 60.0 / (sb >= 20.0 ? sb : bpm) * srcSr;
    }

    // Cuantos compases dura el sample
    double sampleBarCount (int total, double srcSr, double bpm)
    {
        return juce::jmax (1.0, (double) total / barSamplesFor (srcSr, bpm));
    }

    // BAR recorre TODO el sample (0..1 = primer compas..ultimo). SNAP = saltos de compas entero.
    float startPercent (int total, double srcSr, double bpm)
    {
        const double bs = barSamplesFor (srcSr, bpm);
        const double nb = sampleBarCount (total, srcSr, bpm);
        const double b01 = (double) get ("bar");
        double barPos;
        if (get ("barsnap") > 0.5f)
        {
            const double n = juce::jmax (1.0, std::floor (nb + 0.01));
            barPos = std::min (std::floor (b01 * n), n - 1.0);
        }
        else
            barPos = b01 * nb;
        const double pct = (double) get ("start") + barPos * bs * 100.0 / (double) juce::jmax (1, total);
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
        }
    }

    float get (const char* id) { return apvts.getRawParameterValue (id)->load(); }

    juce::AudioProcessorValueTreeState apvts;
    std::vector<float> overview;          // min/max por columna (hilo de interfaz)
    juce::String sampleName;
    std::atomic<double> lastBpm { 120.0 };

private:
    struct Voice { bool active = false, released = false; int note = 0; float vel = 0, env = 0; double pos = 0; juce::uint32 age = 0; };

    void handleMidi (const juce::MidiMessage& m)
    {
        if (m.isNoteOn())
        {
            Voice* v = nullptr;
            for (auto& x : voices) if (! x.active) { v = &x; break; }
            if (v == nullptr) { v = &voices[0]; for (auto& x : voices) if (x.age < v->age) v = &x; }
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

    void render (juce::AudioBuffer<float>& buf, int from, int to)
    {
        if (to <= from) return;
        if (cur == nullptr) { for (auto& v : voices) v.active = false; return; }

        const float* d0 = cur->buf.getReadPointer (0);
        const float* d1 = cur->buf.getReadPointer (cur->buf.getNumChannels() > 1 ? 1 : 0);
        float* o0 = buf.getWritePointer (0);
        float* o1 = buf.getNumChannels() > 1 ? buf.getWritePointer (1) : nullptr;
        const int total = cur->buf.getNumSamples();
        const double loopOut = juce::jmax (2.0, reg.outSecs * hostSr);   // periodo del loop en muestras de salida

        for (int c = from; c < to; c += 32)
        {
            const int e = juce::jmin (c + 32, to);
            const float sp = startSm.skip (e - c);
            const float pt = pitchSm.skip (e - c);
            const int st0 = (int) std::lround ((double) sp * 0.01 * total);

            for (auto& v : voices)
            {
                if (! v.active) continue;

                // wlen = duracion de una vuelta, adv = avance por muestra, scale = muestras de sample por unidad
                double wlen, adv, scale;
                if (modeIdx == 0)
                {   // Note pitch: la nota ES la velocidad del loop (el tono)
                    const double hz = 440.0 * std::pow (2.0, (v.note - 69 + pt) / 12.0);
                    wlen = (double) reg.len; adv = wlen * hz / hostSr; scale = 1.0;
                }
                else
                {   // Sync / Free: la velocidad del loop es fija, el pitch solo cambia el contenido
                    wlen = loopOut; adv = 1.0;
                    scale = (cur->sr / hostSr) * std::pow (2.0, (v.note - 60 + pt) / 12.0);
                }
                const int span = juce::jmax (2, (int) std::ceil (wlen * scale));
                const int st = juce::jlimit (0, juce::jmax (0, total - span), st0);

                for (int i = c; i < e; ++i)
                {
                    if (v.released) { v.env -= (float) relStep; if (v.env <= 0.0f) { v.active = false; break; } }
                    else if (v.env < 1.0f) v.env = juce::jmin (1.0f, v.env + (float) atkStep);

                    const double q = (rev ? wlen - v.pos : v.pos) * scale;
                    int i0 = (int) q;
                    const float fr = (float) (q - i0);
                    i0 %= span;
                    const int i1 = (i0 + 1) % span;
                    const int a = (st + i0) % total, b = (st + i1) % total;
                    const float g = v.vel * v.env * vol;
                    const float l = (d0[a] + (d0[b] - d0[a]) * fr) * g;
                    const float r = (d1[a] + (d1[b] - d1[a]) * fr) * g;
                    if (o1 != nullptr) { o0[i] += l; o1[i] += r; }
                    else o0[i] += 0.5f * (l + r);

                    v.pos += adv;
                    if (v.pos >= wlen) v.pos = std::fmod (v.pos, wlen);
                }
            }
        }
    }

    juce::SmoothedValue<float> startSm, pitchSm;
    juce::AudioFormatManager fm;
    juce::SpinLock sampleLock;
    std::shared_ptr<const Sample> sample, cur;
    std::array<Voice, 8> voices;
    juce::uint32 ageCounter = 0;
    Region reg;
    int modeIdx = 0;
    bool rev = false;
    float vol = 0.7f;
    double relStep = 0.001, atkStep = 0.01, hostSr = 44100.0;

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
        setSize (560, 424);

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

        revBtn.setButtonText ("REVERSE");
        revBtn.setClickingTogglesState (true);
        revBtn.setColour (juce::TextButton::buttonColourId, juce::Colour (0xff262b36));
        revBtn.setColour (juce::TextButton::buttonOnColourId, accent);
        revBtn.setColour (juce::TextButton::textColourOffId, juce::Colours::lightgrey);
        revBtn.setColour (juce::TextButton::textColourOnId, juce::Colours::black);
        addAndMakeVisible (revBtn);

        if (auto* c = dynamic_cast<juce::AudioParameterChoice*> (proc.apvts.getParameter ("mode")))
            modeBox.addItemList (c->choices, 1);
        if (auto* c = dynamic_cast<juce::AudioParameterChoice*> (proc.apvts.getParameter ("div")))
            divBox.addItemList (c->choices, 1);
        sbpmSlider.setSliderStyle (juce::Slider::LinearBar);
        sbpmSlider.setTextBoxStyle (juce::Slider::TextBoxLeft, false, 100, 20);
        sbpmSlider.setColour (juce::Slider::trackColourId, accent.withAlpha (0.5f));
        sbpmSlider.setColour (juce::Slider::backgroundColourId, juce::Colour (0xff262b36));
        sbpmSlider.setColour (juce::Slider::textBoxTextColourId, juce::Colours::white);
        addAndMakeVisible (sbpmSlider);
        snapBtn.setButtonText ("SNAP BARS");
        snapBtn.setClickingTogglesState (true);
        snapBtn.setColour (juce::TextButton::buttonColourId, juce::Colour (0xff262b36));
        snapBtn.setColour (juce::TextButton::buttonOnColourId, accent);
        snapBtn.setColour (juce::TextButton::textColourOffId, juce::Colours::lightgrey);
        snapBtn.setColour (juce::TextButton::textColourOnId, juce::Colours::black);
        addAndMakeVisible (snapBtn);
        addAndMakeVisible (modeBox);
        addAndMakeVisible (divBox);

        setupKnob (lenKnob, lenLabel, "LENGTH");
        setupKnob (barKnob, barLabel, "BAR");
        barKnob.setTextValueSuffix (" bar");
        setupKnob (startKnob, startLabel, "POSITION");
        setupKnob (pitchKnob, pitchLabel, "PITCH");
        setupKnob (relKnob, relLabel, "RELEASE");
        setupKnob (volKnob, volLabel, "VOLUME");
        lenKnob.setTextValueSuffix (" ms");
        startKnob.setTextValueSuffix (" %");
        relKnob.setTextValueSuffix (" ms");
        pitchKnob.setTextValueSuffix (" st");

        using A = juce::AudioProcessorValueTreeState;
        revAtt   = std::make_unique<A::ButtonAttachment> (proc.apvts, "reverse", revBtn);
        modeAtt  = std::make_unique<A::ComboBoxAttachment> (proc.apvts, "mode", modeBox);
        divAtt   = std::make_unique<A::ComboBoxAttachment> (proc.apvts, "div", divBox);
        lenAtt   = std::make_unique<A::SliderAttachment> (proc.apvts, "length", lenKnob);
        startAtt = std::make_unique<A::SliderAttachment> (proc.apvts, "start", startKnob);
        relAtt   = std::make_unique<A::SliderAttachment> (proc.apvts, "release", relKnob);
        volAtt   = std::make_unique<A::SliderAttachment> (proc.apvts, "volume", volKnob);
        pitchAtt = std::make_unique<A::SliderAttachment> (proc.apvts, "pitch", pitchKnob);
        barAtt   = std::make_unique<A::SliderAttachment> (proc.apvts, "bar", barKnob);
        snapAtt  = std::make_unique<A::ButtonAttachment> (proc.apvts, "barsnap", snapBtn);
        sbpmAtt  = std::make_unique<A::SliderAttachment> (proc.apvts, "sbpm", sbpmSlider);

        sbpmSlider.textFromValueFunction = [] (double v) -> juce::String
        {
            return v >= 20.0 ? "BPM " + juce::String (v, 1) : juce::String ("BPM: AUTO");
        };
        barKnob.setTextBoxIsEditable (false);
        barKnob.textFromValueFunction = [this] (double v) -> juce::String
        {
            if (cur == nullptr) return juce::String ("-");
            const double nb = proc.sampleBarCount (cur->buf.getNumSamples(), cur->sr, proc.lastBpm.load());
            if (proc.get ("barsnap") > 0.5f)
            {
                const double n = juce::jmax (1.0, std::floor (nb + 0.01));
                return "Bar " + juce::String ((int) std::min (std::floor (v * n), n - 1.0) + 1) + "/" + juce::String ((int) n);
            }
            return juce::String (v * nb + 1.0, 2) + "/" + juce::String (nb, 1);
        };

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
    }
    void mouseDrag (const juce::MouseEvent& e) override { if (dragging) setPositionFromX (e.x); }
    void mouseUp (const juce::MouseEvent&) override
    {
        if (dragging)
        {
            dragging = false;
            if (auto* p = proc.apvts.getParameter ("start")) p->endChangeGesture();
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
            float peak = 0.001f;
            for (auto v : proc.overview) peak = juce::jmax (peak, std::abs (v));
            const float sc = 0.9f * r1.getHeight() * 0.5f / peak, cw = r1.getWidth() / 512.0f;
            g.setColour (juce::Colour (0xff5b6270));
            for (int b = 0; b < 512 && (size_t) (2 * b + 1) < proc.overview.size(); ++b)
            {
                const float x = r1.getX() + (b + 0.5f) * cw;
                g.drawLine (x, r1.getCentreY() - proc.overview[(size_t) (2 * b + 1)] * sc, x,
                            r1.getCentreY() - proc.overview[(size_t) (2 * b)] * sc + 1.0f, cw);
            }
            {   // lineas de compas
                const double bs = proc.barSamplesFor (cur->sr, proc.lastBpm.load());
                const double tot = (double) cur->buf.getNumSamples();
                if (bs > 1.0 && tot / bs <= 64.0)
                {
                    g.setColour (juce::Colours::white.withAlpha (0.18f));
                    for (double k = 0.0; k * bs < tot; k += 1.0)
                        g.drawVerticalLine ((int) (r1.getX() + r1.getWidth() * (float) (k * bs / tot)), r1.getY(), r1.getBottom());
                }
            }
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
        float peak = 0.0001f;
        for (auto v : slicePeaks) peak = juce::jmax (peak, std::abs (v));
        const float sc = 0.9f * r2.getHeight() * 0.5f / peak, cw = r2.getWidth() / 256.0f;
        g.setColour (accent);
        for (int b = 0; b < 256 && cur != nullptr; ++b)
        {
            const float x = r2.getX() + (b + 0.5f) * cw;
            g.drawLine (x, r2.getCentreY() - slicePeaks[(size_t) (2 * b + 1)] * sc, x,
                        r2.getCentreY() - slicePeaks[(size_t) (2 * b)] * sc + 1.0f, cw);
        }
        g.setColour (juce::Colours::grey);
        g.setFont (13.0f);
        g.drawText (proc.get ("reverse") > 0.5f ? "LOOPED SLICE (reverse)" : "LOOPED SLICE", sliceRect.reduced (10, 6), juce::Justification::topLeft);
        g.setColour (juce::Colours::white.withAlpha (0.85f));
        g.setFont (14.0f);
        g.drawText (info, sliceRect.reduced (10, 6), juce::Justification::topRight);
    }

    void resized() override
    {
        loadBtn.setBounds (400, 10, 140, 28);
        overviewRect = { 20, 60, 520, 70 };
        sliceRect = { 20, 138, 520, 110 };
        modeBox.setBounds (20, 262, 130, 30);
        divBox.setBounds (160, 262, 130, 30);
        revBtn.setBounds (300, 262, 100, 30);
        snapBtn.setBounds (410, 262, 130, 30);
        sbpmSlider.setBounds (250, 8, 140, 24);

        juce::Slider* k[6] = { &lenKnob, &barKnob, &startKnob, &pitchKnob, &relKnob, &volKnob };
        juce::Label* l[6] = { &lenLabel, &barLabel, &startLabel, &pitchLabel, &relLabel, &volLabel };
        for (int i = 0; i < 6; ++i)
        {
            const int x = 20 + i * 87;
            l[i]->setBounds (x, 306, 84, 16);
            k[i]->setBounds (x, 322, 84, 92);
        }
    }

private:
    void setPositionFromX (int x)
    {
        const float pct = juce::jlimit (0.0f, 100.0f, (float) (x - overviewRect.getX()) * 100.0f / (float) overviewRect.getWidth());
        if (auto* p = proc.apvts.getParameter ("start")) p->setValueNotifyingHost (p->convertTo0to1 (pct));
    }

    void timerCallback() override
    {
        cur = proc.getSample();
        slicePeaks.assign (512, 0.0f);
        info = {};
        const int mode = (int) std::lround (proc.get ("mode"));
        if (cur != nullptr)
        {
            const int total = cur->buf.getNumSamples();
            reg = proc.computeRegion (total, cur->sr, proc.lastBpm.load());
            const bool rev = proc.get ("reverse") > 0.5f;
            const float* d = cur->buf.getReadPointer (0);
            for (int b = 0; b < 256; ++b)
            {
                const int bb = rev ? 255 - b : b;
                const int a = reg.start + (int) ((long long) reg.len * bb / 256);
                const int z = juce::jmax (a + 1, reg.start + (int) ((long long) reg.len * (bb + 1) / 256));
                const int step = juce::jmax (1, (z - a) / 32);
                float mn = 0.0f, mx = 0.0f;
                for (int i = a; i < z && i < total; i += step) { mn = juce::jmin (mn, d[i]); mx = juce::jmax (mx, d[i]); }
                slicePeaks[(size_t) (2 * b)] = mn;
                slicePeaks[(size_t) (2 * b + 1)] = mx;
            }
            const double ms = reg.outSecs * 1000.0;
            info = juce::String (ms, ms < 10.0 ? 2 : 1) + " ms";
            if (mode == 0) info << "   pitch = MIDI note";
            else if (ms < 125.0) info << "   " << juce::String (1000.0 / ms, 1) << " Hz   " << noteName (1000.0 / ms);
        }
        divBox.setEnabled (mode == 1);
        divBox.setAlpha (mode == 1 ? 1.0f : 0.4f);
        lenKnob.setEnabled (mode != 1);
        lenKnob.setAlpha (mode != 1 ? 1.0f : 0.4f);
        barKnob.updateText();
        sbpmSlider.updateText();
        repaint();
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
    juce::Rectangle<int> overviewRect, sliceRect;
    std::shared_ptr<const Sample> cur;
    Region reg;
    std::vector<float> slicePeaks;
    juce::String info;
    bool dragging = false;
    std::unique_ptr<juce::FileChooser> chooser;

    juce::TextButton loadBtn, revBtn;
    juce::ComboBox modeBox, divBox;
    juce::TextButton snapBtn;
    juce::Slider sbpmSlider;
    juce::Slider lenKnob, barKnob, startKnob, pitchKnob, relKnob, volKnob;
    juce::Label lenLabel, barLabel, startLabel, pitchLabel, relLabel, volLabel;

    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> revAtt, snapAtt;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> modeAtt, divAtt;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> sbpmAtt, barAtt, lenAtt, startAtt, pitchAtt, relAtt, volAtt;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (MicroLooperEditor)
};

juce::AudioProcessorEditor* MicroLooper::createEditor() { return new MicroLooperEditor (*this); }

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new MicroLooper(); }
