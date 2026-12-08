"""Compatibility for the clock and reporting update to the frozen fair study."""
import json


# Only these released runner/report pairs have the same scientific protocol.
# All other code, data, environment, hardware and config hashes must still match.
_PREVIOUS = {
    'fair_comparision.py': '86960c08de3910e66d61c3606e703e0cb5f66adea1094530ea7fca243ec69d30',
    'fair_report.py': 'd94647dc700754b1752d159e81716a8cdf0f01ef554c06d8663991d47ab76a29',
}
_CURRENT = {
    'fair_comparision.py': '93030900bb4a1884e250c02d791d5a22b7bf5ff8c61a9fbce359283bf15df62b',
    'fair_report.py': '6f9cc4324e35c89a0812b00fe979c58354e5d7261a71bc673aa75f1daa383737',
}


def install_run_plan(path, proposal):
    from scaling import install_manifest

    if path.is_file():
        original = json.loads(path.read_text())
        old_code = original['code']
        new_code = proposal['code']
        if (all(old_code.get(name) == digest for name, digest in _PREVIOUS.items())
                and all(new_code.get(name) == digest for name, digest in _CURRENT.items())
                and 'fair_resume.py' not in old_code and 'fair_resume.py' in new_code):
            expected = dict(original, code=old_code | _CURRENT |
                            {'fair_resume.py': new_code['fair_resume.py']})
            if expected == proposal:
                # Preserve the original plan and the provenance of previously paid fits.
                install_manifest(path.with_name('resume-runner.json'), {
                    'original': _PREVIOUS, 'updated': _CURRENT,
                    'compatibility_module': new_code['fair_resume.py'],
                })
                return
    install_manifest(path, proposal)
