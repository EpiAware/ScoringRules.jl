# Release notes

Every release of this package is published as a GitHub release. The most recent are reproduced below, as they were written there.

## v1.0.0

Released 2026-11-20. [Read it on GitHub](https://github.com/EpiAware/ScoringRules.jl/releases/tag/v1.0.0).

First release: a Julia port of the R scoringRules package (version 1.1.3), with thanks to the authors of that package.

**Merged pull requests:**
- chore: auto-increment version to 0.1.1 (#1) (@github-actions[bot])

- ci(deps): bump julia-actions/cache from 2 to 3 (#2) (@dependabot[bot])

- ci(deps): bump actions/checkout from 4 to 7 (#3) (@dependabot[bot])

- chore(deps): update JET requirement from 0.9, 0.10 to 0.9, 0.10, 0.11 (#7) (@dependabot[bot])

- chore(deps): update DifferentiationInterfaceTest requirement from 0.9, 0.10 to 0.9, 0.10, 0.11 (#8) (@dependabot[bot])

- ci(deps): bump the github-actions group across 1 directory with 9 updates (#24) (@dependabot[bot])

- Add member weights to the sample CRPS and DSS scores (#26) (@sbfnk-bot)

- style: fix comment indentation in docs_config.jl (#27) (@sbfnk-bot)

- docs: drop R bug reports from the differences-from-R page (#37) (@sbfnk-bot)

- Add the error-spread score ess_moments (#38) (@sbfnk-bot)

- Add censored and conditional likelihood scores for ensemble forecasts (#39) (@sbfnk-bot)

- Mirror R's quantile index fuzz in the sample quantile helper (#40) (@sbfnk-bot)

- Return NaN from owcrps when no ensemble member has positive weight (#41) (@sbfnk-bot)

- Return NaN from dss when the forecast variance does not exist (#42) (@sbfnk-bot)

- Add member weights to vs, mmds and the weighted ensemble scores (#43) (@sbfnk-bot)

- Add BoundaryMass wrapper exposing point-mass CRPS variants (#44) (@sbfnk-bot)

- Add the pairwise weight matrix w_vs to twvs and owvs (#45) (@sbfnk-bot)

- docs: add Related packages README section required by the QA standard (#49) (@sbfnk-bot)

- chore: depend on registered EpiAwarePackageTools 0.3.0 instead of the git main pin (#50) (@sbfnk-bot)

- chore(deps): bump the julia group across 1 directory with 3 updates (#51) (@dependabot[bot])

- Add member weights to the sample log score (beyond R) (#52) (@sbfnk-bot)

- Raise Distributions compat floor to 0.25.124 (#53) (@sbfnk-bot)

- Real AD scenarios + AD-safe CRPS for beta_inc/gamma_inc families (#54) (@sbfnk-bot)

- Enable org branding and add the CRPS logo (#56) (@sbfnk-bot)

- Correct the README license badge to GPL-2.0-or-later (#58) (@sbfnk-bot)

- ci: hand-apply the current managed template-sync and Register workflows (#59) (@sbfnk-bot)

- docs: add Sam Abbott as an author and record ORCIDs in the citation metadata (#60) (@sbfnk-bot)

- fix: run tests through TestItemRunner's public API (#61) (@sbfnk-bot)

- chore: migrate the formatter from JuliaFormatter to Runic (#63) (@sbfnk-bot)

- docs: correct the AD support map and name the real blockers (#64) (@sbfnk-bot)

- ci(deps): bump the github-actions group with 7 updates (#65) (@dependabot[bot])

- chore(deps): update EpiAwarePackageTools requirement from =0.3.0 to =0.3.0, 0.4 in the julia group (#66) (@dependabot[bot])

- docs: scope the attribution request so divergence doesn't outdate it (#67) (@sbfnk-bot)

- ci(deps): bump the github-actions group with 7 updates (#69) (@dependabot[bot])

- fix: stub the AD backends tutorial around an Enzyme GC-rooting segfault (#71) (@sbfnk)

- Re-apply the EpiAwarePackageTools managed standard (#74) (@sbfnk-bot)

- Point release notes at GitHub releases (#76) (@sbfnk-bot)

- Fix the Julia 1.13 resolve and the docs npm resolve (#97) (@sbfnk)

- Re-apply the managed EpiAware standard (#99) (@sbfnk-bot)

- chore(deps): update DocStringExtensions requirement from 0.9 to 0.9, 0.10 in the julia group across 1 directory (#100) (@dependabot[bot])

- chore(deps): bump the julia-isolated group across 4 directories with 15 updates (#103) (@dependabot[bot])

- Set the version to 1.0.0 (#104) (@sbfnk-bot)

- Return the mean pinball loss from the multi-level quantile score (#106) (@sbfnk-bot)

- chore(deps): update Mooncake requirement to 0.5.70 in /test/ADFixtures in the julia-isolated group across 1 directory (#107) (@dependabot[bot])

- Check against R scoringRules master (#109) (@sbfnk-bot)

- Score only the families R scoringRules scores (#111) (@sbfnk-bot)

- Score a zero-scale normal forecast as R does (#114) (@sbfnk-bot)

- Keep the logistic CRPS finite where R does (#115) (@sbfnk-bot)

- Score a large-mean Poisson forecast as R does (#116) (@sbfnk-bot)

- Score a truncated Student-t with a far bound as R does (#118) (@sbfnk-bot)

- Reject the sample-score inputs R stops on (#120) (@sbfnk-bot)

- Add R's smooth weight and chaining functions (#121) (@sbfnk-bot)

- Re-apply the managed workflow standard (#122) (@sbfnk-bot)

- Score a zero-bandwidth ensemble as point masses in logs and clogs, as R does (#124) (@sbfnk-bot)

- Reject Inf and NaN in univariate sample scores, as R does (#125) (@sbfnk-bot)

- Drop member weights from the sample log score, as in R (#126) (@sbfnk-bot)

- Add a light-mode version of the logo (#128) (@sbfnk-bot)

**Closed issues:**
- Student-t CRPS (and Beta/LogLogistic) aren't AD-differentiable — beta_inc/cdf(TDist) don't propagate dual numbers (#6)

- Add member weights to the sample log and Dawid–Sebastiani scores (#9)

- Quality-parity review vs the org standard (#10)

- Gamma, GEV and Poisson crps are not ForwardDiff-differentiable (gamma_inc has no Dual method) (#11)

- Branch protection (#14)

- Sample quantile helper fuzz rule diverges from R at near-integer n*p (#28)

- owcrps throws when no ensemble member has positive weight; R and the other ow* scores return NaN (#29)

- dss error behaviour inconsistent when the forecast variance does not exist (#30)

- Add the error-spread score (R ess_moments) (#31)

- Add the censored likelihood score for samples (R clogs_sample) (#32)

- Support member weights in vs, mmds, and the weighted ensemble scores (#33)

- Support the pairwise weight matrix (w_vs) in twvs and owvs (#34)

- Public entry points for the point-mass distribution variants (#35)

- Upstream R scoringRules bugs found during validation (to report upstream) (#36)

- Point the release-notes docs page at GitHub Releases (#47)

- Template sync failed: managed infra has drifted (#68)

- Template sync failed: managed infra has drifted (#73)

- Template sync failed: managed infra has drifted (#82)

- Release nudge: ScoringRules has 178 unreleased commit(s) on main (#83)

- Release nudge: ScoringRules has 178 unreleased commit(s) on main (#96)

- Release nudge: ScoringRules has 182 unreleased commit(s) on main (#101)

- Template sync failed: managed infra has drifted (#110)

Every release, including any older than those above, is listed on the [releases page](https://github.com/EpiAware/ScoringRules.jl/releases).
