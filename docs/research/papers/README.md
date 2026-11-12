# Paper Notes

One note per paper that influences a decision. Notes are written from the source
itself, in our own words, and say how far the source was read.

## Index

| Note | Paper | Depth | Verdict |
| --- | --- | --- | --- |
| [gui2021-fpdr.md](gui2021-fpdr.md) | Gui et al. (2021), *Towards automatic field plant disease recognition* | Full text and code | Use: primary paper |
| [singh2020-plantdoc.md](singh2020-plantdoc.md) | Singh et al. (2020), *PlantDoc* | Full preprint; repository listing | Use: external test A |

## Queue (read so far only through abstracts, search results or a summarising tool)

Most recent first, following the supervisor's preference for newer work.

| Paper | Why it matters | Status |
| --- | --- | --- |
| Salman, Muhammad and Han (2025), ViT with mixture of experts, *Frontiers in Plant Science* | PlantVillage-to-PlantDoc numbers for ViT and CNN baselines | Full text seen through a tool; protocol details unclear |
| Stevens et al. (2024), BioCLIP (venue to confirm) | Published zero-shot results on PlantVillage and PlantDoc | Tables seen through a tool |
| Wei et al. (2024), PlantWild and MVPDR, ACM Multimedia | In-the-wild dataset; CLIP baselines; published class descriptions | Full text seen through a tool; prompt files read |
| Arshad et al. (2025), AgEval, WACV | Vision-language models on agricultural tasks | Abstract only |
| Shabrina et al. (2024), potato dataset, *Data in Brief* | Camera-captured potato field images | Seen through a tool |
| Vishniakov, Shen and Liu (2024), ConvNet vs Transformer, Supervised vs CLIP | Model behaviour beyond ImageNet accuracy | Abstract only |
| Kumar et al. (2022), fine-tuning distorts pretrained features, ICLR | Linear probing against fine-tuning out of distribution | Abstract only |
| Noyan (2022), bias in PlantVillage (preprint) | Background pixels alone predict the class | Abstract only |
| Bai et al. (2021), Are Transformers More Robust Than CNNs? | Matched comparison of the two families | Abstract only |
| Mohanty, Hughes and Salathé (2016), *Frontiers in Plant Science* | PlantVillage benchmark; same-leaf grouping; web-image result | Seen through a tool |
| A search for 2024 to 2026 cross-dataset plant disease studies | Newer baselines and protocols | Not started |

## Template

```markdown
# <First author> et al. (<year>): <title>

| | |
| --- | --- |
| **Authors** | |
| **Venue** | <journal or conference, volume, pages; peer-reviewed or preprint> |
| **DOI** | |
| **Code and data** | <links, licence> |
| **BibTeX key** | |
| **Depth of reading** | <full text / abstract only / code read / unverified>, with date |
| **Role in this project** | |
| **Recommendation** | <use / reject / defer> |

## What the authors propose
## Data
## Evaluation setting          <what was trained on what, tested on what, how models were selected>
## Reported results             <numbers with table or figure references>
## Limitations stated by the authors
## Points to note (our reading) <kept apart from the authors' claims>
## Relevance and adaptation
```

The headings follow the supervisor's guidance for the literature review: what is
proposed, which data, compared against what, which measures, which results,
anything notable, limitations and future work, and where the code is.

## Local PDFs

Publisher PDFs are kept in `pdf/`, which Git ignores. They are for private study
and are not redistributed.

| File | Paper | SHA-256 |
| --- | --- | --- |
| `pdf/gui2021_towards_automatic_field_plant_disease_recognition.pdf` | Gui et al. (2021) | `5392de8e2174ea88f47d6eb7a8ad4ad781dd159ddc740f660dc25e44fa8dda19` |

## Bibliography

`../references.bib` holds BibTeX entries whose details were checked against the
source. An entry is added when its note is written.
