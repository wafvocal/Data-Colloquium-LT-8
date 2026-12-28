# Methods and number audit

Scope: `README.md`, `main.ipynb` (prose built by `scripts/build_report.py`), figure titles and alt text (`scripts/make_figures.py`), and the code in `src/vgcwin/`. Every check below was rerun against `results/*.csv`, `data/interim/teams.csv` and `data/processed/features.csv` as they are at commit `16945c0`. Recomputations used the package's own functions (`models.tune`, `models.proportional_chance`, `modelling_sample`, `target`, `feature_columns`) with the same seeds (2026 to 2045), unless a row says otherwise.

## Summary verdict

The pipeline itself is sound. The scaler sits inside the pipeline, tuning is nested, no record, place or points column reaches the features, the type chart is correct, and every number the notebook prose quotes is read from `results/` and matches it. The rendered `main.ipynb` is identical to a fresh build.

The headline claim needs reframing, for three reasons.

1. **The target mixes tournament stages.** 228 of the 1,302 teams (17.5%) did not play exactly nine games: the five small events plus GCF day-2 and top-cut players. Of these, 98.7% are winners, because extra rounds can only be reached with a strong record. Among the remaining 1,074 nine-game GCF teams the winning share is 38.5%. On those rows the pooled model scores 0.616, which is no better than always predicting "below" (0.615).
2. **No inference backs the statement that 0.620 is "just under" the bar.** With a Nadeau-Bengio corrected resampled t, the 95% CI for the mean is [0.588, 0.653]. It contains the 0.625 bar and excludes 0.50 by a wide margin. So the model is clearly better than chance and statistically indistinguishable from the bar.
3. **Mega forms are mostly unresolved.** 1,283 of 1,302 modelled teams carry a Mega Stone holder recorded under its base name, and that member gets base-form stats and types.

The repeat-player check, the Figure 4 gap intervals and the colloquium comparison claim more than they show. Several README numbers are typed by hand, and two of them are wrong (389 should be 421 teams; 54 tests should be 55).

Counts: **Critical 2, Major 6, Minor 12.**

## Findings

| ID | Severity | Location | Finding and evidence | Recommended fix |
|---|---|---|---|---|
| F01 | Critical | `dataset.modelling_sample`, `target`; report 2.3, 4.3; README abstract | **The target is partly set by tournament structure.** GCF non-dropped teams played 9 games (1,074) or 15 to 20 (172). The 9-game teams top out at 6 wins (7-2 went to day 2), so inside that group "winning" means exactly 6-3 (413 of 1,074, 38.5%). Every team with a number of games other than 9 is a day-2, top-cut or small-event finisher, and 225 of these 228 are winners. A logistic model separates these rows from 9-game rows with CV AUC 0.636, and small-event rows from GCF rows with AUC 0.627, so stage and event identity can partly be learnt from the sheets. Per-row results of the L2 SVM over the 20 splits: all rows 0.6205; GCF rows 0.6157 (bar 0.628); 9-game rows **0.616 against a majority rate of 0.615** (bar 0.660, AUC 0.644); small-event rows 0.730 (all winners). Trained and tested on 9-game GCF only (n=1,074): accuracy 0.648, sd 0.025, AUC 0.640, majority rate 0.614, bar 0.658. The 0.57 threshold also means different things at different game counts: at least 5/8, 6/9, 9/15 and 12/20 wins. | Make a homogeneous population the primary analysis: GCF only, with 9-game and day-2 teams reported apart or the number of rounds as a stratum. Report the majority-class rate and AUC next to accuracy and the bar. Keep the pooled run as a sensitivity check. Compute the subgroup numbers in `train_models.py` and quote them. |
| F02 | Critical | `stats.form_name`, `StatLookup.match`; report 3.1; README "What changed" | **Mega forms are mostly unresolved.** Of 8,341 member slots holding a Mega Stone without a "Mega" name, 8,339 have a matching `<Species>-Mega[-X/Y]` row in the stat table, yet all of them get base-form stats and types. 1,283 of 1,302 modelled teams have at least one such member. Each Mega adds 100 BST, and 233 modelled member slots would change type (for example Meganium to Grass/Fairy, Charizard + Charizardite X to Fire/Dragon, plus Aggron, Lopunny and Gyarados). Only the 119 slots written "Mega X" (23 in the sample) resolve, so the same Pokémon gets different features depending on how the sheet was written. 210 slots of "Floette" holding Floettite (34 in the sample) match regular Floette (BST 371) rather than Eternal Flower Floette (551). Stat correlations (README "Do stat averages matter?") and matchup scores are therefore measured with error. | Resolve name plus held stone to the Mega entry (`Charizardite X/Y` gives the suffix). Map Floette plus Floettite to Floette-Eternal (or to Floette-Mega once Mega resolution is in). Rebuild, rerun, and regenerate `form_fix_changes.csv`. Reword "some Mega forms" in the README and report. |
| F03 | Major | `modelling_sample`; report 2.3, 7 | **Outcome-dependent exclusion of dropped teams.** 4,641 of 6,016 clean teams (77%) are excluded as dropped. 781 of them had at least 8 games, and 511 of those (65.4%) were above 0.57, including most of the roughly 240 day-2 players who dropped with 7+ wins. Dropping depends on results, so the sample is conditioned on a post-outcome variable. Sensitivity check (all teams with at least 8 games, n=2,083, 55.2% winners, 10 splits): accuracy 0.598, AUC 0.631, bar 0.632. | Report this sensitivity run. State in 2.3 that the estimand is "among players who did not drop". Optionally weight by games, or model win rate as a binomial outcome using every team's record. |
| F04 | Major | Report abstract, 4.3, 6; README; Fig 6 title "just under the bar" | **No test or CI for the mean against the bar.** The 20 splits overlap (80% shared training rows), so the naive SE (CI [0.607, 0.634]) is too small. The Nadeau-Bengio corrected SE, sd·√(1/20 + 0.2/0.8) = 0.0155, gives a CI of **[0.588, 0.653]**: t = -0.31 against 0.625 (one-sided p = 0.62) and t = 7.8 against 0.50. L1 SVM: [0.588, 0.652]. RF: [0.567, 0.629]. "Just under" reads a 0.005 gap as a finding. The 1.25×PCC rule (Hair et al.) is a heuristic, not a test. | Report corrected CIs, or repeated 5×2 or 10×10 CV with a corrected t, and say "indistinguishable from the 1.25×PCC bar and clearly above chance (AUC 0.66)". Add a CI column to `model_summary.csv`. |
| F05 | Major | `models.grouped_split_check`; report 3.3, 4.6, 6; README table row 4 | **The grouped split cannot detect repeat-player leakage.** 1,292 of 1,302 sample names are unique, and only 20 rows (10 names) repeat, so grouping by name barely changes the splits. Accuracy 0.614 against 0.620 says nothing about player skill leaking. The 106 repeat names are counted over all 6,016 clean teams, not the sample. Name matching also misses handle changes. The README answer "No" and the conclusion "the result holds when players are kept apart" overclaim. | Report that only 10 names repeat in the sample, so player overlap is negligible by construction. Drop the check as evidence, or replace it with a sentence. If kept, report the paired difference per split. |
| F06 | Major | `explore.feature_association`; Fig 4; report 4.1; README "about 19 points" | **Multiple comparisons and selection in Figure 4.** 62 flags are tested with unadjusted 95% percentile intervals, and the 8 largest and 6 smallest gaps are shown. Fisher exact tests: 36/62 have p<0.05, 33 survive BH and 16 survive Holm. Of the six negative flags shown, only Intimidate (Holm p=0.009) and Sludge Bomb (0.0495) survive Holm. Armor Tail fails even BH (q=0.082), and Shadow Ball, Helping Hand and Competitive fail Holm. Restricted to 9-game GCF teams (F01), the positive gaps shrink by 3 to 5 points (Adaptability 19.7 to 14.7, Aqua Jet 19.6 to 15.1, Kowtow Cleave 18.9 to 15.8), and Armor Tail (p=0.30) and Helping Hand (p=0.19) lose nominal significance. | Show Holm- or BH-adjusted intervals (or simultaneous bootstrap max-t bands), mark which survive, and stratify by event and rounds (Cochran-Mantel-Haenszel). Quote "about 15 to 20 points" only with the stratified figure. |
| F07 | Major | `features.archetype_features`, `move_features`; `models.importance`; report 4.5 | **Duplicate and near-duplicate features distort importance.** `move_tailwind` equals `archetype_tailwind` and `move_trick_room` equals `archetype_trick_room`, so only 84 of the 86 features are distinct. Nine pairs have \|r\| > 0.9, including Last Respects with Adaptability (0.93), Kowtow Cleave with Defiant (0.92), Matcha Gotcha with Hospitality (0.99) and Sand Stream with archetype_sand (0.99). Permutation importance splits credit across copies: Kowtow Cleave has the third-largest gap but importance 0.004. Only 1 of 86 features has mean importance above 2 sd. | Drop exact duplicates. Use grouped permutation importance over correlated clusters or per-Pokémon kits, or report standardised SVM coefficients with their spread over splits. |
| F08 | Major | Report 4.6 | **Overconfident comparison with the colloquium version.** "Confirms the colloquium conclusion on firmer ground" compares the v0 GBM (0.623 on one split) with a different model (L2 SVM 0.620). The same GBM now scores 0.597 (sd 0.020), below the v0 figure. | Compare like with like (GBM 0.597 against 0.623), and say that the v0 single-split figure falls inside the current split spread. Remove "confirms … on firmer ground". |
| F09 | Minor | Report 2.3 (`small_winning` sentence), Section 7 | **Wrong mechanism given for the 100% small-event winners.** The prose says all small-event qualifiers win "because only players who stayed to the end of a short event met the eight-game rule". In fact 73 non-dropped players with fewer than 8 games also stayed to the end. Small events have fewer than 8 Swiss rounds, so reaching 8 games requires top cut. | Reword to say that the eight-game rule keeps only top-cut finishers in events with fewer than eight Swiss rounds. |
| F10 | Minor | `models.SPECS` grids | **Chosen values sit on the edge of the grid.** L2 SVM picks C=0.01, the smallest value, in 17/20 splits. GBM picks lr=0.01, also the smallest, in 12/20. The optimum may lie outside the grid. | Extend the C grid to 1e-4 and the lr grid to 0.001, or use a log-uniform search. |
| F11 | Minor | `train_models.py` best = `summary.iloc[0]` | **The best model is picked by mean test accuracy.** It then drives the confusion matrix, the importance and the grouped check. L2 against L1 SVM differ by 0.0006, a tie. | Call the two linear SVMs tied, or choose the model by inner-CV score. |
| F12 | Minor | `models.summarise` `chosen_mode`; report 4.2 "settles at k = 6" | **The kNN mode is a tie.** k=6 and k=20 are each chosen 3 times, and `mode().iloc[0]` returns the smaller one. The mean validation curve peaks at k=22. | Report the distribution of chosen values or the curve argmax, and break ties explicitly. |
| F13 | Minor | `models.importance` | **Importance uses the modal C on the same splits the model was chosen on.** The effect is small here (C=0.01 in 17/20 splits). | Use the per-split tuned estimator, or note the choice. |
| F14 | Minor | Fig 6 subtitle "95% range"; `figures.models_figure` | **The bars are ±1.96 sd of split scores, not a CI for the mean.** Readers are likely to read them as CIs. | Label them "middle 95% of split scores", or draw the corrected CI from F04. |
| F15 | Minor | `features.top_moves` / `top_abilities` in `build_features` | **The top-40 moves and top-15 abilities are picked from all 6,016 clean teams, including test and non-sample rows.** The choice uses counts only, not the target, so there is no target leakage. Picking from the sample only changes 2 moves (Icy Wind, Stomping Tantrum) and 2 abilities (Cursed Body, Armor Tail). | Acceptable. Say so in 3.1, or pick inside each training fold for strictness. |
| F16 | Minor | `features._team_abilities_with_megas` | **The base-name substring rule makes false matches.** The base of `Charizardite Y` is "Charizard", so "Mega Charizard X" also gains Drought. 4 teams are wrongly flagged as sun (0 in the sample). The "Gengar" base matches only Mega Gengar, and "Mega" in "Meganium" matches no base, so neither causes errors, but the rule is fragile. Item matching is case-sensitive, so 6 slots ("froslassite", "tyranitarite", "gengarite", "charizardite y") miss their ability. The Blue Orb and Red Orb bases can never match a name. | Map Mega names to stones explicitly (`{"Mega Charizard Y": "Drought", …}`) and lower-case items before lookup. |
| F17 | Minor | `stats.StatLookup.match` fuzzy defaults (`name_matches.csv`) | **Fuzzy matches assume the default form.** Basculegion maps to Basculegion-Male (399 sample teams, the most consequential case), although the Female form has different Atk and SpA. Palafin maps to Palafin-Zero, though it fights as Hero (BST 457 against 650). Others: Aegislash-Shield, Lycanroc-Midday, Meowstic-Male. | Map known battle forms explicitly (Palafin-Hero). Document the default-form choices and test sensitivity for Basculegion. |
| F18 | Minor | `typechart.defensive_scores` | **The type chart is correct, but abilities are ignored.** It has 51 super-effective, 61 resisted and 8 immune pairs, which matches generation 6+, and the orientation is right. Ability immunities (Levitate, Flash Fire, Water Absorb, Storm Drain and similar) are ignored, so Rotom-Wash counts as weak to Ground. Ability flags record pre-Mega abilities (for example Unnerve on Aerodactylite holders). | Note the limitation, or add Levitate and absorb abilities to the scores. |
| F19 | Minor | README | **README numbers are typed by hand, and two are wrong.** (a) "changes at least one feature for up to 389 modelled teams": 389 is the maximum for one feature (poison matchup), while **421** modelled teams change at least one feature (1,980 of all clean teams). The report 3.1 sentence has the same wording problem. (b) "54 tests": `pytest --collect-only` finds **55**. (c) "About five minutes" (README) against "about four minutes" (report 3.4, evaluation only) is a scope difference, but it reads as a contradiction. | Generate the README numbers from `results/` as the report does, or add a check in `check_prose.py`. Add `teams_any_change` to `form_fix_changes.csv`. |
| F20 | Minor | Report 4.2; Fig 5 alt text and title | **Hard-coded curve summaries.** "About 0.55 and 0.62" matches the ±1 sd band (0.551 to 0.619), not the mean curves (0.563 to 0.608). "About 0.68 and 0.60" for the linear SVMs: the CV training means are 0.686 to 0.690 (0.69), validation 0.592 to 0.608. | Compute both from `model_curves.csv` and state which quantity is meant. |

## Number trace

Status key: **OK** = matches the source; **mismatch** = disagrees with the source or misstates it; **hard-coded** = correct now but typed into the text rather than read from a file (the README is entirely hand-written).

| Number | Where | Source / recomputation | Status |
|---|---|---|---|
| 6,434 scraped | README, abstract, Fig 1 | filter_counts total | OK (README hard-coded) |
| 1,302 teams | README, report, Figs 1-2 | filter_counts / target_balance | OK (README hard-coded) |
| 86 features | README, abstract | len(feature_importance)=86; 84 distinct (F07) | OK (README hard-coded) |
| 20 splits; seeds 2026 to 2045 | README, 3.2 | config N_SPLITS=20, SEED=2026 | OK (seeds hard-coded) |
| 0.620 accuracy (sd 0.028) | README, abstract, Fig 6 title | model_summary svm_l2 0.62050, 0.02822 | OK (README hard-coded) |
| ROC AUC 0.660 | README, abstract | 0.65962 | OK (README hard-coded) |
| 0.625 bar | README, report, Fig 6 | target_balance 0.62525; per-split mean 0.62523 | OK |
| 0.500 PCC | 2.3 | 0.50020 | OK |
| 7 of 20 splits | README, abstract, 4.3 | share 0.35 × 20; recount 7 | OK (README hard-coded) |
| "just under the bar" | README, abstract, 4.3, 6, Fig 6 title | Corrected CI [0.588, 0.653] contains 0.625 | Overconfident (F04) |
| "weak but measurable signal" | README, abstract | t=7.8 against 0.5; AUC 0.66 | OK |
| about 19 points | README | gaps 18.6 to 19.7 (Adaptability 19.7, Aqua Jet 19.6, Kowtow 18.9, Last Respects 18.8, Defiant 18.6); 14 to 16 on 9-game teams | Hard-coded; unadjusted (F06) |
| 19.7 Adaptability gap | abstract, 4.1 | feature_association 0.19707 | OK |
| 19.6 / 18.9 Aqua Jet, Kowtow gaps and CIs | 4.1 | feature_association | OK |
| -10.8 Intimidate, 39% share | 4.1 | -0.10846 (p=0.0002), 0.386 | OK |
| 99.92% Protect | 2.4 | 0.999232 | OK |
| 0.16 attack / 0.12 HP | README | 0.1644 / 0.1211 | OK (hard-coded); stats mismeasured (F02) |
| 0.164 / 0.121 / -0.077 | 2.4 | stat_correlations | OK |
| 0.614 grouped | README, 4.6 | grouped_split mean 0.6144 (sd 0.0289, AUC 0.653) | OK (README hard-coded); uninformative (F05) |
| 106 names | README, 1, 3.3 | recomputed 106 (over all clean teams, not the sample) | OK (README hard-coded); context missing (F05) |
| 20 sample rows share a name | 3.3 | recomputed 20 (10 names) | OK |
| 1,365 rows (v0) | README, 2.3, 4.6 | archive MODELING_class_FINAL.ipynb cell 3: 1365 entries | Hard-coded, OK |
| 0.623 / 0.606 / 0.664 / 0.625 (v0) | 4.6 | archive cell 37: 0.6227 / 0.6058 / 0.664; cell 11: 0.6253 | Hard-coded, OK; comparison overclaims (F08) |
| up to 389 modelled teams, "at least one feature" | README, 3.1 | max single feature = 389 (poison); union = 421 | Mismatch (F19) |
| 42 to 89 entries | 2.1 | small events scraped 49, 42, 69, 89, 76 | Hard-coded, OK |
| 1,350 forms | 2.1 | stat table 1,350 rows | Hard-coded, OK |
| 418 malformed (6.5%), 6,016 clean | 2.2, Fig 1 | filter_counts | OK |
| 9 place NA, 7 after cleaning, all dropped | 2.2 | recomputed 9 / 7, all GCF dropped | OK |
| 231 names, 222 exact, 9 fuzzy | 2.2 | name_matches | OK; Mega resolution incomplete (F02) |
| 4,641 dropped (77%), 73 short, 21.6% kept | 2.3 | filter_counts | OK |
| 1,246 GCF (95.7%), 6,109 (95%) | 2.1, 2.3, 7 | filter_counts | OK |
| 1,089 nine-game teams | 2.3 | recomputed 1,089 (1,074 GCF + 15 small) | OK |
| 0.581 / 0.556 / 0.130 win rate | 2.3, 7 | recomputed 0.5810 / 0.5556 / 0.1303 | OK |
| 638 winning (49.0%) | 2.3, Fig 2 | target_balance | OK |
| 56 small-event teams, all 56 winning | 2.3 | filter_counts | OK; mechanism misstated (F09) |
| 191 species; Sneasler 49% | 2.4, Fig 3 | pokemon_usage | OK |
| Floette-Eternal 65% / Farigiraf 41% | 2.4, Fig 3 title | top-15 share_winning 0.646 / 0.413 | OK |
| about 0.55 and 0.62 | 4.2, Fig 5 alt | ±1 sd band 0.551 to 0.619; means 0.563 to 0.608 | Hard-coded; ambiguous (F20) |
| "near 0.6" | Fig 5 title | means 0.563 to 0.608 | Hard-coded, OK |
| about 0.68 and 0.60 | 4.2 | CV train 0.686 to 0.690, val 0.592 to 0.608 | Hard-coded; 0.69 better (F20) |
| RF train 0.965 | 4.2 | 0.96547 | OK |
| XGB depth 2, GBM lr 0.01 | 4.2 | modal = curve argmax | OK; GBM on grid edge (F10) |
| k = 6 | 4.2 | modal tie 6/20 (3 each); argmax 22 | Mismatch in meaning (F12) |
| C = 0.01 | (best_c) | 17/20 splits; grid edge | OK (F10) |
| 0.595 to 0.598 others | 4.3 | xgb 0.5954, rf/knn 0.5977 | OK |
| F1 0.609 | 4.3 | 0.60869 | OK |
| 64% / 60% class recall | 4.4 | 1697/2660 = 0.638, 1542/2560 = 0.602 | OK |
| "About 62% of each class" | Fig 7 title | mean 0.620 | OK |
| Aqua Jet 3.5, Unburden 2.5 points | 4.5 | 0.03483, 0.02519 | OK |
| 73 of 86 positive | 4.5 | recomputed 73 | OK |
| ten shuffles; 1,000 resamples | 3.3, Fig 4 | n_repeats=10; n_boot=1000 | Hard-coded, OK |
| 54 tests | README | pytest collects 55 | Mismatch (F19) |
| about five minutes / about four minutes | README / 3.4 | not timed in this audit | Inconsistent (F19) |
| five problems | 1 | five listed | OK |
| "Kits of Basculegion and Kingambit…" | Fig 4 title | top 5 gaps are those kits; Flower Veil 6th | Hard-coded, OK |
| "every mean lies left of the line" | Fig 6 alt | all six means < 0.6252 | OK (not computed) |

## Ranked fixes (no new data needed)

1. **Stratify the population (F01, F09).** Run the primary model on GCF only and report 9-game and day-2 teams apart. Add the majority-class rate and AUC to every accuracy statement.
2. **Resolve Mega Stones and Floettite holders to their Mega or Eternal entries (F02),** then rebuild features and results.
3. **Replace "just under the bar" with corrected-resampled CIs (F04).** Phrase the result as "indistinguishable from the 1.25×PCC heuristic, clearly above chance".
4. **Apply a multiplicity correction to Figure 4 and stratify it by event and rounds (F06).**
5. **Add the dropped-team sensitivity run and state the estimand (F03).**
6. **Restate the grouped split as a null-power check, or drop it (F05),** and remove "confirms the colloquium conclusion on firmer ground" (F08).
7. **Drop duplicate columns and use grouped importance (F07).**
8. **Widen the C and learning-rate grids (F10), call the L1/L2 SVM result a tie (F11), and report the kNN choice distribution (F12).**
9. **Generate README numbers from `results/` (F19, F20).** Fix 389 to 421 and 54 to 55, and add the README to `check_prose.py`.
10. **Fix the Mega substring bug and the item case (F16).** Document the default forms and Palafin-Hero (F17) and the ability immunities (F18).
