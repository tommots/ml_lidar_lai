"""Give HELIOS++ channel 0 the scanner's full-waveform settings.

helios.Survey.run() always applies Survey.full_waveform_settings to the scanner through
Scanner::applySettingsFWF(settings), which sets device 0 only. batch_scan.py builds its Survey without FWF
settings, so device 0 would run the Python defaults (1 ns window, 0.25 ns bins, beam sample quality 3), while
channels 1-5 of the L2 model keep the <FWFSettings> of the scanner XML (2.5 ns window).

With this directory on PYTHONPATH and PENTEST_FWF set to the JSON of fwf_channel0.json, Python imports this module
at start-up, in batch_scan.py's driver and in its --worker subprocess, and every Survey.run() first sets
Survey.full_waveform_settings to these values. Without PENTEST_FWF the module does nothing.
"""
import json
import os

_cfg = os.environ.get("PENTEST_FWF", "").strip()
if _cfg:
    import helios
    from helios import units

    _c = json.loads(_cfg)
    _fwf = helios.FullWaveformSettings(beam_sample_quality=int(_c["beam_sample_quality"]),
                                       win_size=float(_c["win_size_ns"]) * units.ns,
                                       bin_size=float(_c.get("bin_size_ns", 0.25)) * units.ns)
    _orig_run = helios.Survey.run

    def _run(self, *args, **kwargs):
        self.full_waveform_settings = _fwf
        print(f"[pentest hook] channel-0 FWF: {json.dumps(_c, sort_keys=True)}", flush=True)
        return _orig_run(self, *args, **kwargs)

    helios.Survey.run = _run
