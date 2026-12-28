#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include <array>
#include <atomic>
#include <vector>

constexpr int numFx = 6, numSteps = 1024; // 1 step = 1 beat
const char* const fxNames[numFx] = { "Filter", "Mute", "Tape Stop", "Stutter", "Riser", "Reverb" };
const juce::uint32 fxColours[numFx] = { 0xffff6b4a, 0xffe8e8e8, 0xffff5fa8, 0xffffd23f, 0xff4aa8ff, 0xff3fd6a0 };

struct StrokeFX : juce::AudioProcessor
{
    std::array<std::array<std::atomic<bool>, numSteps>, numFx> grid {};
    std::array<std::atomic<float>, numSteps> peaks {};
    std::atomic<double> playBeat { 0.0 };
    std::atomic<int> beatsPerBar { 4 };
    juce::AudioProcessorValueTreeState params;

    struct Voice { float env = 0; int n = 0, step = -1, start = 0, end = 1; };
    std::array<Voice, numFx> voices;
    juce::dsp::StateVariableTPTFilter<float> lowpass, highpass;
    juce::Reverb reverb;
    juce::AudioBuffer<float> tape, stutter;
    juce::Random noise;
    double sr = 44100, expected = -1;

    static juce::AudioProcessorValueTreeState::ParameterLayout layout()
    {
        juce::AudioProcessorValueTreeState::ParameterLayout l;
        for (int i = 0; i < numFx; ++i)
            l.add (std::make_unique<juce::AudioParameterFloat> (juce::ParameterID { "mix" + juce::String (i), 1 },
                   juce::String (fxNames[i]) + " Mix", 0.0f, 1.0f, 1.0f));
        l.add (std::make_unique<juce::AudioParameterFloat> (juce::ParameterID { "out", 1 }, "Output dB", -24.0f, 6.0f, 0.0f));
        l.add (std::make_unique<juce::AudioParameterBool> (juce::ParameterID { "bypass", 1 }, "Bypass", false));
        l.add (std::make_unique<juce::AudioParameterBool> (juce::ParameterID { "limit", 1 }, "Limiter", false));
        l.add (std::make_unique<juce::AudioParameterChoice> (juce::ParameterID { "loop", 1 }, "Free Loop",
               juce::StringArray { "Loop off", "Loop 1 bar", "Loop 2 bars", "Loop 4 bars", "Loop 8 bars", "Loop 16 bars" }, 0));
        return l;
    }
    float limitGain = 1;
    juce::AudioProcessorParameter* getBypassParameter() const override { return params.getParameter ("bypass"); }

    StrokeFX() : AudioProcessor (BusesProperties().withInput ("In", juce::AudioChannelSet::stereo())
                                                  .withOutput ("Out", juce::AudioChannelSet::stereo())),
                 params (*this, nullptr, "state", layout()) {}

    bool isBusesLayoutSupported (const BusesLayout& b) const override
    {
        auto o = b.getMainOutputChannelSet();
        return o == b.getMainInputChannelSet() && (o == juce::AudioChannelSet::mono() || o == juce::AudioChannelSet::stereo());
    }

    void prepareToPlay (double rate, int block) override
    {
        sr = rate;
        juce::dsp::ProcessSpec spec { rate, (juce::uint32) block, 2 };
        lowpass.prepare (spec);
        highpass.prepare (spec);
        highpass.setType (juce::dsp::StateVariableTPTFilterType::highpass);
        reverb.setSampleRate (rate);
        reverb.setParameters ({ 0.85f, 0.4f, 0.5f, 0.5f, 1.0f, 0.0f });
        tape.setSize (2, (int) (rate * 4));
        stutter.setSize (2, (int) (rate * 4));
        voices = {};
        expected = -1;
    }
    void releaseResources() override {}

    void processBlock (juce::AudioBuffer<float>& buf, juce::MidiBuffer&) override
    {
        juce::ScopedNoDenormals noDenormals;
        double bpm = 120, ppq = 0;
        bool playing = false;
        if (auto* head = getPlayHead())
            if (auto pos = head->getPosition())
            {
                playing = pos->getIsPlaying();
                bpm = pos->getBpm().orFallback (120.0);
                ppq = pos->getPpqPosition().orFallback (0.0);
                if (auto ts = pos->getTimeSignature()) beatsPerBar = juce::jmax (1, ts->numerator * 4 / ts->denominator);
            }
        if (playing && std::abs (ppq - expected) > 0.01) // jump or loop
            for (auto& v : voices) { v.env = 0; v.step = -1; }

        const double inc = bpm / 60.0 / sr, spb = sr * 60.0 / bpm;
        const float fade = (float) (1.0 / (0.005 * sr));
        float mix[numFx];
        for (int f = 0; f < numFx; ++f) mix[f] = *params.getRawParameterValue ("mix" + juce::String (f));
        const int channels = juce::jmin (2, buf.getNumChannels());
        const bool bypass = *params.getRawParameterValue ("bypass") > 0.5f;
        const int choice = (int) params.getRawParameterValue ("loop")->load();
        const double loopBeats = choice > 0 ? (1 << (choice - 1)) * beatsPerBar.load() : 0.0;

        for (int i = 0; i < buf.getNumSamples(); ++i)
        {
            double beat = ppq + i * inc;
            if (loopBeats > 0 && beat >= 0) beat = std::fmod (beat, loopBeats);
            const int step = (playing && beat >= 0 && beat < numSteps) ? (int) beat : -1;
            float x[2] = { buf.getSample (0, i), buf.getSample (channels - 1, i) };

            if (step >= 0)
            {
                const float level = juce::jmax (std::abs (x[0]), std::abs (x[1]));
                const bool newStep = (int) (beat - inc) != step;
                peaks[(size_t) step] = newStep ? level : juce::jmax (peaks[(size_t) step].load(), level);
            }

            for (int f = 0; f < numFx; ++f)
            {
                auto& v = voices[(size_t) f];
                const bool on = ! bypass && step >= 0 && grid[(size_t) f][(size_t) step];

                if (on && step != v.step)
                {
                    const bool fresh = v.step < 0 || step != v.step + 1;
                    v.step = step;
                    v.end = step + 1;
                    while (v.end < numSteps && grid[(size_t) f][(size_t) v.end]) ++v.end;
                    if (fresh)
                    {
                        v.start = step;
                        while (v.start > 0 && grid[(size_t) f][(size_t) v.start - 1]) --v.start;
                        v.n = 0;
                        if (f == 0) lowpass.reset();
                        if (f == 4) { highpass.reset(); noise.setSeed (1234 + step); }
                        if (f == 5) reverb.reset();
                    }
                }
                if (! on) v.step = -1;

                v.env = juce::jlimit (0.0f, 1.0f, v.env + (on ? fade : -fade));
                if (v.env <= 0.0f) continue; // untouched signal

                const float t = (float) juce::jlimit (0.0, 1.0, (beat - v.start) / juce::jmax (1, v.end - v.start));
                float wet[2] = { x[0], x[1] };

                if (f == 0 || f == 4)
                {
                    auto& filter = f == 0 ? lowpass : highpass;
                    const float hz = f == 0 ? 18000.0f * std::pow (200.0f / 18000.0f, t) : 20.0f * std::pow (200.0f, t);
                    filter.setCutoffFrequency (juce::jmin (hz, (float) sr * 0.45f));
                    const float hiss = f == 4 ? (noise.nextFloat() - 0.5f) * 0.25f * t * t : 0.0f;
                    for (int c = 0; c < 2; ++c) wet[c] = filter.processSample (c, x[c]) + hiss;
                }
                else if (f == 1) { wet[0] = wet[1] = 0; }
                else if (f == 2)
                {
                    const double len = juce::jmin ((v.end - v.start) * spb, (double) tape.getNumSamples());
                    if (v.n < tape.getNumSamples())
                        for (int c = 0; c < 2; ++c) tape.setSample (c, v.n, x[c]);
                    const double n = juce::jmin ((double) v.n, len);
                    const int read = juce::jlimit (0, tape.getNumSamples() - 1, (int) (n - n * n / (2.0 * len)));
                    const float gain = (float) juce::jmax (0.0, 1.0 - n / len);
                    for (int c = 0; c < 2; ++c) wet[c] = tape.getSample (c, read) * gain;
                }
                else if (f == 3)
                {
                    const int len = juce::jlimit (1, stutter.getNumSamples(), (int) (spb / 2)); // 1/8 note
                    const int edge = juce::jmax (1, (int) (0.002 * sr));
                    for (int c = 0; c < 2; ++c)
                    {
                        if (v.n < len) stutter.setSample (c, v.n, x[c]);
                        else
                        {
                            const int p = v.n % len;
                            wet[c] = stutter.getSample (c, p) * juce::jmin (1.0f, p / (float) edge, (len - p) / (float) edge);
                        }
                    }
                }
                else reverb.processStereo (&wet[0], &wet[1], 1);

                ++v.n;
                for (int c = 0; c < 2; ++c) x[c] += v.env * mix[f] * (wet[c] - x[c]);
            }
            for (int c = 0; c < channels; ++c) buf.setSample (c, i, x[c]);
        }
        expected = ppq + buf.getNumSamples() * inc;
        playBeat = loopBeats > 0 ? std::fmod (ppq, loopBeats) : ppq;
        const float db = *params.getRawParameterValue ("out");
        if (bypass) return;
        if (db != 0.0f) buf.applyGain (juce::Decibels::decibelsToGain (db));
        if (*params.getRawParameterValue ("limit") > 0.5f)
            for (int i = 0; i < buf.getNumSamples(); ++i)
            {
                float peak = 0;
                for (int c = 0; c < channels; ++c) peak = juce::jmax (peak, std::abs (buf.getSample (c, i)));
                limitGain = juce::jmin (limitGain + (1.0f - limitGain) * (float) (20.0 / sr), peak > 0.98f ? 0.98f / peak : 1.0f);
                for (int c = 0; c < channels; ++c) buf.setSample (c, i, buf.getSample (c, i) * limitGain);
            }
    }

    void getStateInformation (juce::MemoryBlock& dest) override
    {
        auto state = params.copyState();
        juce::String s;
        for (auto& lane : grid)
            for (auto& cell : lane) s << (cell ? "1" : "0");
        state.setProperty ("grid", s, nullptr);
        if (auto xml = state.createXml()) copyXmlToBinary (*xml, dest);
    }
    void setStateInformation (const void* data, int size) override
    {
        if (auto xml = getXmlFromBinary (data, size))
        {
            auto state = juce::ValueTree::fromXml (*xml);
            const auto s = state["grid"].toString();
            for (int f = 0; f < numFx; ++f)
                for (int i = 0; i < numSteps; ++i) grid[(size_t) f][(size_t) i] = s[f * numSteps + i] == '1';
            params.replaceState (state);
        }
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "StrokeFX"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}
};

struct Editor : juce::AudioProcessorEditor, private juce::Timer
{
    using Snapshot = std::vector<bool>;
    StrokeFX& p;
    juce::TextButton undo { "Undo" }, redo { "Redo" }, clear { "Clear" }, save { "Save preset" };
    juce::ToggleButton bypass { "Bypass" }, limit { "Limiter" };
    juce::ComboBox tool, snap, loop;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> bypassLink, limitLink;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> loopLink;
    struct Zone { int lane, start, length; };
    struct Preset { juce::String name; std::vector<Zone> zones; };
    std::vector<Preset> presets;
    juce::OwnedArray<juce::TextButton> tiles;
    std::vector<Snapshot> future;
    Snapshot base;
    int bars = 16, zoneA = 0, zoneB = 0, grabbed = 0, edge = 0;
    std::array<juce::Slider, numFx + 1> knobs;
    std::vector<std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment>> links;
    std::vector<Snapshot> history;
    int firstBar = 0, lane = -1;
    bool erasing = false;

    Editor (StrokeFX& owner) : AudioProcessorEditor (owner), p (owner)
    {
        for (auto* c : std::initializer_list<juce::Component*> { &tool, &snap, &undo, &redo, &clear, &save, &loop, &bypass, &limit }) addAndMakeVisible (c);
        tool.addItemList ({ "Brush", "Eraser", "Move/Resize" }, 1);
        tool.setSelectedId (1);
        loop.addItemList (p.params.getParameter ("loop")->getAllValueStrings(), 1);
        loopLink = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment> (p.params, "loop", loop);
        bypassLink = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment> (p.params, "bypass", bypass);
        limitLink = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment> (p.params, "limit", limit);
        save.onClick = [this] { savePreset(); };
        snap.addItem ("Snap 1 beat", 1);
        snap.addItem ("Snap 2 beats", 2);
        snap.addItem ("Snap 1 bar", 3);
        snap.setSelectedId (1);
        clear.onClick = [this] { remember(); restore (Snapshot (numFx * numSteps, false)); };
        undo.onClick = [this] { if (! history.empty()) { future.push_back (snapshot()); restore (history.back()); history.pop_back(); } };
        redo.onClick = [this] { if (! future.empty()) { history.push_back (snapshot()); restore (future.back()); future.pop_back(); } };
        for (int i = 0; i <= numFx; ++i)
        {
            auto& k = knobs[(size_t) i];
            k.setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
            k.setTextBoxStyle (juce::Slider::NoTextBox, false, 0, 0);
            k.setPopupDisplayEnabled (true, true, this);
            k.setColour (juce::Slider::rotarySliderFillColourId, juce::Colour (i < numFx ? fxColours[i] : 0xff888888));
            addAndMakeVisible (k);
            links.push_back (std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (
                p.params, i < numFx ? "mix" + juce::String (i) : juce::String ("out"), k));
        }
        setResizable (true, true);
        setResizeLimits (800, 400, 1800, 1100);
        loadPresets();
        setSize (1000, 540);
        startTimerHz (30);
    }

    static juce::File folder() { return juce::File::getSpecialLocation (juce::File::userApplicationDataDirectory).getChildFile ("StrokeFX"); }
    void loadPresets()
    {
        presets = { { "Drop Prep", { { 0, 0, 7 }, { 1, 7, 1 } } }, { "Build Up", { { 4, 0, 8 }, { 3, 6, 2 } } },
                    { "Tape End", { { 2, 0, 4 } } }, { "Wash Out", { { 5, 0, 8 }, { 0, 4, 4 } } } };
        for (auto& file : folder().findChildFiles (juce::File::findFiles, false, "*.preset"))
        {
            Preset pr { file.getFileNameWithoutExtension(), {} };
            auto v = juce::StringArray::fromTokens (file.loadFileAsString(), false);
            for (int i = 0; i + 2 < v.size(); i += 3)
                pr.zones.push_back ({ juce::jlimit (0, numFx - 1, v[i].getIntValue()), v[i + 1].getIntValue(), v[i + 2].getIntValue() });
            presets.push_back (pr);
        }
        tiles.clear();
        for (auto& pr : presets)
        {
            auto* b = tiles.add (new juce::TextButton (pr.name));
            b->addMouseListener (this, false);
            addAndMakeVisible (b);
        }
        resized();
    }
    void savePreset() // saves up to 16 bars, starting with the first painted bar in view
    {
        const int bpb = p.beatsPerBar, from = firstBar * bpb, to = juce::jmin (numSteps, from + bars * bpb);
        int first = to;
        for (int f = 0; f < numFx; ++f)
            for (int i = from; i < first; ++i) if (p.grid[(size_t) f][(size_t) i]) first = i;
        if (first == to) return;
        first = first / bpb * bpb;
        const int last = juce::jmin (to, first + 16 * bpb);
        juce::String text;
        for (int f = 0; f < numFx; ++f)
            for (int i = first; i < last; ++i)
                if (p.grid[(size_t) f][(size_t) i])
                {
                    int e = i;
                    while (e < last && p.grid[(size_t) f][(size_t) e]) ++e;
                    text << f << " " << i - first << " " << e - i << " ";
                    i = e;
                }
        folder().createDirectory();
        folder().getNonexistentChildFile ("My preset", ".preset").replaceWithText (text);
        loadPresets();
    }
    void fill (int f, int a, int b, bool value)
    {
        for (int i = juce::jmax (0, a); i < juce::jmin (numSteps, b); ++i) p.grid[(size_t) f][(size_t) i] = value;
    }
    int snapSize() const { return snap.getSelectedId() == 3 ? p.beatsPerBar.load() : snap.getSelectedId(); }
    int stepAt (int x) const
    {
        const auto a = timeline();
        return firstBar * p.beatsPerBar + juce::jlimit (0, a.getWidth() - 1, x - a.getX()) * bars * p.beatsPerBar / a.getWidth();
    }
    void mouseUp (const juce::MouseEvent& e) override
    {
        const int index = tiles.indexOf (dynamic_cast<juce::TextButton*> (e.eventComponent));
        const auto pos = e.getEventRelativeTo (this).getPosition();
        if (index < 0 || ! timeline().contains (pos)) return;
        remember();
        const int at = stepAt (pos.x) / snapSize() * snapSize();
        for (auto& z : presets[(size_t) index].zones) fill (z.lane, at + z.start, at + z.start + z.length, true);
        repaint();
    }
    Snapshot snapshot() const
    {
        Snapshot s;
        for (auto& l : p.grid) for (auto& c : l) s.push_back (c);
        return s;
    }
    void remember()
    {
        future.clear();
        history.push_back (snapshot());
        if (history.size() > 50) history.erase (history.begin());
    }
    void restore (const Snapshot& s)
    {
        for (int i = 0; i < numFx * numSteps; ++i) p.grid[(size_t) (i / numSteps)][(size_t) (i % numSteps)] = s[(size_t) i];
        repaint();
    }

    juce::Rectangle<int> timeline() const { return getLocalBounds().withTrimmedTop (50).withTrimmedBottom (90).withTrimmedLeft (90).withTrimmedRight (120); }
    void timerCallback() override { repaint(); }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff15171c));
        const auto area = timeline().toFloat();
        const int bpb = p.beatsPerBar, first = firstBar * bpb, count = bars * bpb;
        const float w = area.getWidth() / count, h = area.getHeight() / numFx;
        for (int f = 0; f < numFx; ++f)
        {
            const float y = area.getY() + f * h;
            g.setColour (juce::Colour (fxColours[f]));
            g.drawText (fxNames[f], 8, (int) y, 80, (int) h, juce::Justification::centredLeft);
            for (int i = 0; i < count && first + i < numSteps; ++i)
                if (p.grid[(size_t) f][(size_t) (first + i)])
                    g.fillRect (area.getX() + i * w, y + 2, w, h - 4);
        }
        for (int i = 0; i < count && first + i < numSteps; ++i)
        {
            const float x = area.getX() + i * w, amp = juce::jmin (1.0f, p.peaks[(size_t) (first + i)].load()) * area.getHeight();
            g.setColour (juce::Colours::white.withAlpha (0.12f));
            g.fillRect (x + 1, area.getCentreY() - amp / 2, w - 2, amp);
            g.fillRect (x, area.getY(), 1.0f, area.getHeight());
            if (i % bpb == 0)
            {
                g.setColour (juce::Colours::white);
                g.fillRect (x, area.getY() - 6, 1.0f, area.getHeight() + 6);
                g.drawText (juce::String (firstBar + i / bpb + 1), (int) x + 3, (int) area.getY() - 18, 40, 14, juce::Justification::left);
            }
        }
        const double pos = p.playBeat - first;
        if (pos >= 0 && pos < count) g.fillRect (area.getX() + (float) pos * w, area.getY(), 2.0f, area.getHeight());
        for (int i = 0; i <= numFx; ++i)
        {
            g.setColour (juce::Colours::white);
            g.drawText (i < numFx ? fxNames[i] : "Output", knobs[(size_t) i].getX(), getHeight() - 20, knobs[(size_t) i].getWidth(), 16, juce::Justification::centred);
        }
    }

    void resized() override
    {
        juce::Component* top[] = { &tool, &snap, &undo, &redo, &clear, &save, &loop, &bypass, &limit };
        for (int i = 0; i < 9; ++i) top[i]->setBounds (4 + i * (getWidth() - 8) / 9, 8, (getWidth() - 8) / 9 - 4, 24);
        for (int i = 0; i < tiles.size(); ++i) tiles[i]->setBounds (getWidth() - 114, 50 + i * 28, 108, 24);
        for (int i = 0; i < tiles.size(); ++i) tiles[i]->setVisible (tiles[i]->getBottom() < getHeight() - 90);
        const int w = getWidth() / (numFx + 1);
        for (int i = 0; i <= numFx; ++i) knobs[(size_t) i].setBounds (i * w, getHeight() - 82, w, 60);
    }

    void mouseDown (const juce::MouseEvent& e) override
    {
        if (e.eventComponent != this) return;
        lane = -1;
        if (! timeline().contains (e.getPosition())) return;
        const int f = juce::jlimit (0, numFx - 1, (e.y - timeline().getY()) * numFx / timeline().getHeight());
        erasing = e.mods.isRightButtonDown() || tool.getSelectedId() == 2;
        grabbed = stepAt (e.x);
        const bool moving = tool.getSelectedId() == 3 && ! erasing;
        if (moving && ! p.grid[(size_t) f][(size_t) juce::jmin (grabbed, numSteps - 1)]) return;
        lane = f;
        remember();
        base = history.back();
        if (moving)
        {
            zoneA = zoneB = juce::jmin (grabbed, numSteps - 1);
            while (zoneA > 0 && p.grid[(size_t) f][(size_t) zoneA - 1]) --zoneA;
            while (zoneB < numSteps && p.grid[(size_t) f][(size_t) zoneB]) ++zoneB;
            edge = grabbed == zoneB - 1 ? 1 : grabbed == zoneA ? -1 : 0;
        }
        mouseDrag (e);
    }
    void mouseDrag (const juce::MouseEvent& e) override
    {
        if (e.eventComponent != this || lane < 0) return;
        const int size = snapSize(), step = stepAt (e.x);
        if (tool.getSelectedId() == 3 && ! erasing)
        {
            const int delta = juce::roundToInt ((step - grabbed) / (double) size) * size;
            int a = zoneA, b = zoneB;
            if (edge <= 0) a += delta;
            if (edge >= 0) b += delta;
            if (edge < 0) a = juce::jmin (a, b - 1);
            if (edge > 0) b = juce::jmax (b, a + 1);
            restore (base);
            fill (lane, zoneA, zoneB, false);
            fill (lane, a, b, true);
        }
        else fill (lane, step / size * size, step / size * size + size, ! erasing);
        repaint();
    }
    void mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& d) override
    {
        const float move = std::abs (d.deltaX) > std::abs (d.deltaY) ? d.deltaX : d.deltaY;
        if (e.mods.isCommandDown()) bars = juce::jlimit (4, 64, move > 0 ? bars / 2 : bars * 2);
        else firstBar += move < 0 ? 1 : -1;
        firstBar = juce::jlimit (0, juce::jmax (0, numSteps / p.beatsPerBar.load() - bars), firstBar);
        repaint();
    }
};

juce::AudioProcessorEditor* StrokeFX::createEditor() { return new Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new StrokeFX(); }
