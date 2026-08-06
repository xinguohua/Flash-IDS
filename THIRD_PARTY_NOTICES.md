# Third-party data notices

AttackWeaver's versioned instruction corpus combines openly licensed threat
reports, scenario metadata, and attack-data descriptions from the following
projects. Every generated record preserves its source identity, source-record
hash, transformation identifier, and output hash in
`data/instruction_corpus/corpus_provenance.jsonl`.

## APTsDataset

- Project: [Comprehensive Advanced Persistent Threats Dataset](https://github.com/AbSamad99/APTsDataset)
- License: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)
- Attribution: Abdulrahman Syed, Boubakr Nour, Makan Pourzandi, Chadi Assi,
  and Mourad Debbabi, “Comprehensive Advanced Persistent Threats Dataset,”
  *IEEE Networking Letters*, 2025. DOI: 10.1109/LNET.2025.3551989.
- AttackWeaver use: report/scenario summaries and ATT&CK technique mappings
  used to construct grounded step-selection and coverage-determination records.

The corpus retains the dataset name and source identifier on each derived
record. The CC BY 4.0 attribution notice is also preserved in
`licenses/APTsDataset-CC-BY-4.0.txt`.

## Open Threat Research Forge Security Datasets

- Project: [OTRF Security Datasets](https://github.com/OTRF/Security-Datasets)
- Copyright: © 2021 Open Threat Research Forge
- License: MIT; the complete license text is preserved in
  `licenses/OTRF-MIT.txt`.
- AttackWeaver use: scenario metadata and ATT&CK mappings used to construct
  grounded step-selection and coverage-determination records.

## Splunk Attack Data

- Project: [Splunk Attack Data](https://github.com/splunk/attack_data)
- Copyright notice: Splunk Inc.
- License: Apache License 2.0; the complete license text is preserved in
  `licenses/Splunk-Apache-2.0.txt`.
- AttackWeaver use: attack-data descriptions, scenario metadata, and ATT&CK
  mappings used to construct grounded step-selection and
  coverage-determination records.

## PIDSMaker / Orthrus ground truth

- Project: [PIDSMaker](https://github.com/xinguohua/PIDSMaker)
- License: Apache License 2.0; the complete license text is preserved in
  `licenses/PIDSMaker-Apache-2.0.txt`.
- AttackWeaver use: DARPA TC, ATLAS, and OpTC attack-node annotations under
  `data/ground_truth/orthrus/`, preserved byte-for-byte with their original
  scenario directory and filename identities.

The release builds a SHA-256 catalog over every annotation file before a
scenario evaluation. Canonical graph node IDs provide the complete evaluation
domain, and these annotations provide its attack-positive subset.

## Machine-readable attribution

`data/instruction_corpus/corpus_manifest.json` records the source project and
license for each input family. `report_log_mappings.jsonl` binds reports to
their scenario/log references, and `corpus_provenance.jsonl` binds each final
sample to its exact construction inputs. Together these files form the
redistribution and audit trail for the 3,915-sample corpus.
