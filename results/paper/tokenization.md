# Tokenization statistics

Tokenizer: `xlm-roberta-base`, 5242 texts

| Script | words/text (median) | tokens/text (median) | tokens per word | >128 tokens | >256 tokens |
|---|---|---|---|---|---|
| urdu | 48 | 67 | 1.34 | 30.7% | 15.3% |
| roman | 37 | 66 | 1.75 | 26.7% | 17.6% |

## Head A anchors: the token id the model actually matches

| Anchor word | XLM-R pieces | Piece matched (first piece only) |
|---|---|---|
| inshaallah | `▁in sha allah` | `▁in` |
| mashaallah | `▁mas ha allah` | `▁mas` |
| alhamdulillah | `▁alhamdulillah` | `▁alhamdulillah` |
| shukar | `▁shu kar` | `▁shu` |
| umeed | `▁um eed` | `▁um` |
| himmat | `▁him mat` | `▁him` |
| dua | `▁dua` | `▁dua` |
| allah | `▁ allah` | `▁` |
| khuda | `▁khu da` | `▁khu` |
| tauba | `▁tau ba` | `▁tau` |
| aas | `▁a as` | `▁a` |
| bharosa | `▁bha rosa` | `▁bha` |
| yakeen | `▁yake en` | `▁yake` |
| hosla | `▁hos la` | `▁hos` |
| ummeed | `▁um me ed` | `▁um` |
| zindagi | `▁zindagi` | `▁zindagi` |
| khushi | `▁khu shi` | `▁khu` |
| sukoon | `▁su koon` | `▁su` |

## What the heads select on Roman Urdu input (first 256 tokens)

* Head A finds at least one 'anchor' in **86.3%** of texts.
* Most frequent matched pieces: `▁` (7277), `▁a` (7059), `▁in` (2143), `▁bha` (636), `▁um` (402), `▁khu` (347), `▁shu` (200), `▁zindagi` (167)
* Head B marks **92.1%** of tokens as 'English' (Roman Urdu is ASCII too),
  so Head B is close to mean pooling over the whole text.
