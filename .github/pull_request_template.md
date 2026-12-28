## Summary
<!-- What does this PR change and why? -->

## Checklist
- [ ] `./scripts/verify_release.sh` passes locally (`0` lint findings, all release tests + `.Git` consumer smoke test green)
- [ ] New ops/fixes include regression tests (`*_tests.blood` or `tests/`, never inline `verify`/`dbg` in `lib.blood` or `src/**/*.blood`)
- [ ] If touching `src/ops/` or `src/autograd/`, included `1T` benchmark delta and IEEE-754 parity diff
