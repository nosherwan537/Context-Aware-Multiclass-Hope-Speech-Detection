# Tokenization statistics

Tokenizer: `xlm-roberta-base`, 5242 texts

| Script | words/text (median) | tokens/text (median) | tokens per word | >128 tokens | >256 tokens |
|---|---|---|---|---|---|
| urdu | 48 | 72 | 1.37 | 31.0% | 16.3% |
| roman | 37 | 67 | 1.75 | 26.9% | 18.0% |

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

* Head A finds at least one 'anchor' in **87.2%** of texts.
* Most frequent matched pieces: `▁` (7494), `▁a` (7007), `▁in` (2134), `▁bha` (629), `▁um` (402), `▁khu` (347), `▁shu` (198), `▁zindagi` (167)
* Head B marks **91.4%** of tokens as 'English' (Roman Urdu is ASCII too),
  so Head B is close to mean pooling over the whole text.
