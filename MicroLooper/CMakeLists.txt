cmake_minimum_required(VERSION 3.22)
project(MicroLooper VERSION 0.1.0)

include(FetchContent)
FetchContent_Declare(JUCE
  GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
  GIT_TAG 8.0.4
  GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(JUCE)

juce_add_plugin(MicroLooper
  COMPANY_NAME "MyPlugins"
  PLUGIN_MANUFACTURER_CODE Mypl
  PLUGIN_CODE Mlp1
  FORMATS VST3
  VST3_CATEGORIES Instrument Sampler
  IS_SYNTH TRUE
  NEEDS_MIDI_INPUT TRUE
  NEEDS_MIDI_OUTPUT FALSE
  PRODUCT_NAME "Micro Looper")

target_sources(MicroLooper PRIVATE Plugin.cpp)
target_compile_features(MicroLooper PRIVATE cxx_std_17)
target_compile_definitions(MicroLooper PUBLIC
  JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_USE_MP3AUDIOFORMAT=1 JUCE_VST3_CAN_REPLACE_VST2=0)
target_link_libraries(MicroLooper
  PRIVATE juce::juce_audio_utils
  PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_lto_flags)
