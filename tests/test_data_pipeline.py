from neuromind.constants import CORE_DISEASES
from neuromind.data.builders import CorpusBuilder, stratified_split
from neuromind.data.preprocessing import clean_medical_text, deduplicate_documents
from neuromind.data.sources.pubmed import parse_pubmed_xml
from neuromind.data.sources.seed_corpus import load_seed_corpus
from neuromind.schemas import DocumentRecord


def test_clean_medical_text_strips_html_and_preserves_units():
    raw = "<p>Levodopa&nbsp;100 mg/day</p>\n\n\n\nAll rights reserved."
    cleaned = clean_medical_text(raw)
    assert "<p>" not in cleaned
    assert "100 mg/day" in cleaned
    assert "All rights reserved" not in cleaned


def test_deduplication_removes_exact_and_near_duplicates():
    text = (
        "Alzheimer's disease is characterized by amyloid-beta plaques and neurofibrillary "
        "tangles composed of hyperphosphorylated tau protein in cortical regions."
    )
    docs = [
        DocumentRecord(doc_id="d1", title="T1", text=text, source="pubmed", pmid="1"),
        DocumentRecord(doc_id="d2", title="T2", text=text, source="pubmed", pmid="2"),
        DocumentRecord(
            doc_id="d3",
            title="T3",
            text=text + " Progressive memory loss follows.",
            source="pubmed",
            pmid="3",
        ),
        DocumentRecord(
            doc_id="d4",
            title="T4",
            text=(
                "Ischemic stroke requires rapid non-contrast CT imaging to exclude hemorrhage "
                "prior to intravenous thrombolysis with alteplase or tenecteplase."
            ),
            source="pubmed",
            pmid="4",
        ),
    ]
    unique, dropped = deduplicate_documents(docs, jaccard_threshold=0.7)
    assert len(unique) == 2
    assert dropped == 2
    assert {d.doc_id for d in unique} == {"d1", "d4"}


def test_minhash_high_recall_on_small_edits():
    import random

    rng = random.Random(7)
    vocab = [f"neuroterm{i}" for i in range(400)]
    docs = []
    for g in range(30):
        words = [rng.choice(vocab) for _ in range(180)]
        base = " ".join(words)
        # 4 edits in 180 words -> ~0.78 true 5-gram Jaccard
        edited_words = list(words)
        for pos in (15, 60, 110, 155):
            edited_words[pos] = f"altword{g}_{pos}"
        edited = " ".join(edited_words)
        docs.append(DocumentRecord(doc_id=f"orig_{g}", title="T", text=base, source="pubmed"))
        docs.append(DocumentRecord(doc_id=f"edit_{g}", title="T", text=edited, source="pubmed"))

    unique, dropped = deduplicate_documents(docs, jaccard_threshold=0.70)
    assert dropped >= 27, f"Expected high near-dup recall (>=27/30), got {dropped}"
    assert len(unique) <= 33


def test_seed_corpus_covers_all_eight_diseases(seed_docs):
    present = {d for doc in seed_docs for d in doc.diseases}
    assert set(CORE_DISEASES).issubset(present)
    tiers = {doc.evidence_level for doc in seed_docs}
    assert "established" in tiers
    assert "emerging_research" in tiers


def test_stratified_split_assigns_splits(seed_docs):
    train, val, test = stratified_split(list(seed_docs), seed=42)
    assert len(train) > 0
    assert len(train) + len(val) + len(test) == len(seed_docs)


def test_pubmed_xml_parser():
    xml = """
    <PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation>
          <PMID>12345678</PMID>
          <Article>
            <Journal><Title>Neurology Test</Title>
              <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
            </Journal>
            <ArticleTitle>Parkinson's biomarker review</ArticleTitle>
            <Abstract><AbstractText Label="RESULTS">Alpha-synuclein assays show promise.</AbstractText></Abstract>
            <AuthorList><Author><ForeName>Ada</ForeName><LastName>Lovelace</LastName></Author></AuthorList>
            <PublicationTypeList><PublicationType>Systematic Review</PublicationType></PublicationTypeList>
          </Article>
        </MedlineCitation>
        <PubmedData><ArticleIdList><ArticleId IdType="doi">10.1000/test</ArticleId></ArticleIdList></PubmedData>
      </PubmedArticle>
    </PubmedArticleSet>
    """
    docs = parse_pubmed_xml(xml, disease_hint="parkinsons")
    assert len(docs) == 1
    assert docs[0].pmid == "12345678"
    assert docs[0].year == 2024
    assert docs[0].doi == "10.1000/test"
    assert "RESULTS: Alpha-synuclein" in docs[0].text
