# Contributors
    Gökdeniz BAYIK | Erdoğan BULUT | Mert ÇELEBİ
    B231202063      | B221202021        | B221202024


# Progress Report: Diachronic Word Sense Induction
SemEval-2027 Task 3, Subtask 1. 1 December 2026.

## 1. Project Overview

This project is SemEval-2027 Task 3, Subtask 1, as a whole. The problem is to recover the senses of a word from dated examples when no inventory is supplied, and to measure how the mix of those senses changes across ten periods. Track 1a assigns each usage to the induced senses it expresses. BCubed F1 scores that grouping word by word, then macro-averages the words of each language. Track 1b ranks the words by the change in those sense distributions, and Spearman correlation compares that ranking with the gold ranking. The two tracks share one clustering, so a sense keeps the same identifier in every period. The year is stored with the usage and is used only after the groups exist, when the counts are split by period. The code written so far is track 1a. Track 1b is part of the same system and is the part still to be written.

## 2. Dataset

The benchmark covers Swedish, English, Italian, Spanish, Dutch, and Russian, with usages from about 1880 to 2023. Each language has ten periods of roughly equal length. Swedish has 40 target words and 10 development words, English has 30, and Italian, Spanish, Dutch, and Russian have 15 each. Usages are sampled in every period and annotated by at least three people. The organizers report about 120,000 human annotations. Both tracks read this same sample. Track 1a looks at which usages share a sense. Track 1b looks at how those senses are distributed inside each period.


## 3. Methodology

The encoder is frozen xlm-roberta-large. One multilingual checkpoint covers all six languages, and the hidden state is read at the target token. The model stays frozen, so the adjustable choices sit in the clustering step, where the Swedish development words can decide them for both tracks.

Tokenization uses the fast SentencePiece tokenizer. Subwords that overlap the target are mean-pooled from the last hidden layer. A sentence longer than 256 tokens is reduced to a window centered on the target. Vectors are L2-normalized. Inside each target word, the mean vector is subtracted and the rows are normalized again, which removes the direction shared by every usage of the lemma.

Senses come from average-linkage agglomerative clustering on cosine distance, one hierarchy per language and lemma, covering all ten periods together. The distance threshold in the configuration, 0.5, is a starting point. xlm-roberta-large was trained as a masked language model, so the threshold has to be measured on development data. At most ten clusters are kept, and a cluster of one usage is attached to the nearest larger sense. The default output is one label per usage. A second label, for a usage near two centroids, is implemented and switched off. Identifiers are renumbered from 1 by cluster size and begin again for every word.

Track 1a uses the overlapping form of BCubed, so two senses on one usage can be scored, and a single label is the same formula. Words with fewer than two labeled usages are left out of the macro average.

Track 1b uses those same identifiers. For each word and period it forms a smoothed sense distribution, computes Jensen-Shannon divergence between the nine pairs of consecutive periods, and takes the mean of those nine values as the change score. Words are then ranked inside each language. The task statement fixes consecutive periods and a ranking. The mean is the summary adopted here, and it can be swapped if the scorer defines another summary of the nine values. This step is specified and not yet coded.

## 4. Work Completed and Preliminary Findings

What is running is the track 1a path: loading, alignment, encoding, geometry, clustering, BCubed, and the submission writer. Three commands cache the vectors, score a grid of thresholds, and write the assignment file. The cache records the model, layer, pooling, and window, and a later run refuses a matrix built under other settings. There is no module yet for the period distributions, the divergences, or the ranking.

Thirty-one automated tests pass. On constructed vectors, two compact groups become two senses, a threshold of 2 merges orthogonal groups, and a cap of two senses merges the closer of three groups. English and Swedish copies of one pattern are cut separately. BCubed F1 is 1 when the groupings agree, even if the gold names and the predicted numbers differ. Folding two equal gold senses into one cluster scores 2/3. The prediction command writes one row per usage from a stored matrix.

These checks are not a shared-task score. The checkpoint has not been run, and the workspace has no labeled SemEval file. The open problems are the unpublished column layout, the untuned threshold, and the few usages expected inside one period. An over-split inventory would lower BCubed and would also make the nine divergences jump from period to period, which is why the cluster cap belongs to both tracks. Older spelling remains a risk for alignment and for the hidden states.

## 5. Next Steps

The Codabench release and the submission rules come first: column names, whether character offsets are exclusive, and whether the scorer wants a header. If the gold file still has three annotators, the aggregation rule has to be fixed before either track is tuned.

Encoding is then one cached pass of xlm-roberta-large. On the ten Swedish development words, the grid selects the distance threshold and compares the last layer with the mean of the last four. The second-sense rule stays off unless development BCubed rises. The first errors to read are failed alignments and older Swedish and Russian spelling.

The chosen clustering is then frozen and applied to the evaluation usages. From those assignments, track 1b builds the smoothed period distributions, the nine divergences, and the per-language ranking. Development selection watches BCubed first and Spearman second, since the change ranking is only as good as the senses it is built from. The final report will give per-language BCubed F1, the Spearman correlation of the change ranking, the selected threshold, and the layer comparison.

## References

Amigó, E., Gonzalo, J., Artiles, J., and Verdejo, F. (2009). A comparison of extrinsic clustering evaluation metrics based on formal constraints. *Information Retrieval*, 12(4), 461–486.

Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G., Guzmán, F., Grave, E., Ott, M., Zettlemoyer, L., and Stoyanov, V. (2020). Unsupervised cross-lingual representation learning at scale. *Proceedings of ACL*, 8440–8451.

Tahmasebi, N., Cassotti, P., Morger, F., Siciliani, L., Calò, E., Mosteiro, P., De Pascale, S., and Fedorova, M. (2026). SemEval-2027 Task 3: Semantic change across multiple time periods. https://www.changeiskey.org/event/2027-semeval/
