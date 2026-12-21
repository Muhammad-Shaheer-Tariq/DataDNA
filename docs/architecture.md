# Local MVP architecture

Run one Uvicorn worker. The API loads the three local MLflow champion aliases at startup. The v0.1
adapter maps them to production. Only use trusted local registry artifacts. The bundle uses joblib,
so loading untrusted registry files is unsafe. Restart after alias changes. Uploaded file bodies use
temporary storage. Parsed profiles, normalized distinct sets, sketches and vectors live in memory for
the process lifetime. Restart clears datasets. Bind to loopback and use only public or synthetic files.
There is no authentication, per-user isolation, durable dataset storage or automatic eviction.

The ingestion layer validates each file and samples rows before aggregating. Uploads run the type
classifier once. The CPU release embeds headers locally. Value encoding stays disabled. The optional
no-embedding build records availability internally and emits zero contribution for the required v0.1
embedding score. Interpret that field only with the corresponding release metadata.

The demo scores cross-table column pairs exhaustively up to 50,000 per request. Larger comparisons
return 413. An explicit city/address rule reserves partial suggestions. Other pairs use maximum-weight
assignment above the match threshold per table pair. Partial probability is the underlying equivalence
score. Concept clusters are connected components of non-rejected equivalent edges. Join suggestions
include overlapping and assigned pairs even below the classifier threshold so a reviewer sees risk
warnings. NetworkX multigraph edges carry predicted viability. The export builder whitelists contract
fields. No automatic merges occur.

SQLite stores suggestion ID, task, scorer version, numeric pair features and pseudonymous votes.
One reviewer can replace a vote. The most recent effective decision drives the displayed status.
Retraining ignores unsure votes, conflicts, simulated demo IDs, stale versions and invalid vectors.
The latest comparison supplies drift evidence against the training pair reference. At least 20 pairs
are required. A two-sample KS distance above 0.2 and Bonferroni-adjusted p below 0.05 flag a feature.
Pair dependence and template mix make this an investigation signal only.

The gate compares F1 on a frozen development snapshot and separate subscription feedback fixture.
Promotion requires strict improvements on both and no regression on any family or difficulty slice.
Simulation cannot promote. MLflow stores the decision, reason and score audit. The previous alias
supports rollback after promotion. The operator invokes the reviewed-feedback task after checking
the drift report. No scheduler or automatic public-test reuse is enabled.
