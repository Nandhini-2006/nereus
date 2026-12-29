"""Verified, educational starter neurological corpus & QA benchmark for offline testing.

NOTE: These concise reference summaries are included solely so the full pipeline
(preprocessing, tokenization, smoke training, FAISS RAG, evaluation, and Streamlit UI)
can be tested immediately without requiring network access. For serious research runs,
fetch peer-reviewed literature via `scripts/02_fetch_corpus.py` (PubMed/PMC/MedlinePlus).
"""

from __future__ import annotations

from neuromind.schemas import DocumentRecord, QAExample

_SEED_ENTRIES: list[dict] = [
    {
        "doc_id": "seed_alzheimers_01",
        "title": "Alzheimer's Disease: Pathophysiology, Clinical Features, and Established Management",
        "source": "seed_corpus",
        "journal": "NeuroMind Starter Reference (synthesized from NIH/NIA & WHO summaries)",
        "url": "https://www.nia.nih.gov/health/alzheimers-and-dementia/alzheimers-disease-fact-sheet",
        "year": 2024,
        "pub_types": ["Practice Guideline", "Clinical Overview"],
        "diseases": ["alzheimers", "dementia"],
        "text": (
            "Alzheimer's disease is the most common cause of dementia and a progressive "
            "neurodegenerative disorder affecting memory, executive function, language, and "
            "daily living activities. Established neuropathological hallmarks include extracellular "
            "amyloid-beta plaques and intracellular neurofibrillary tangles composed of "
            "hyperphosphorylated tau protein, accompanied by synaptic loss and cortical atrophy "
            "initially prominent in the hippocampus and entorhinal cortex. Early symptoms typically "
            "involve impaired episodic memory, word-finding difficulty, and disorientation. "
            "Established symptomatic pharmacotherapy includes acetylcholinesterase inhibitors "
            "(donepezil, rivastigmine, galantamine) for mild-to-severe disease and the NMDA "
            "receptor antagonist memantine for moderate-to-severe disease. Anti-amyloid monoclonal "
            "antibodies such as lecanemab and donanemab have received regulatory approval in some "
            "jurisdictions for early symptomatic Alzheimer's disease with confirmed amyloid pathology, "
            "though monitoring for amyloid-related imaging abnormalities (ARIA) is required."
        ),
    },
    {
        "doc_id": "seed_alzheimers_02",
        "title": "Emerging Biomarkers and Blood-Based Assays in Alzheimer's Disease",
        "source": "seed_corpus",
        "journal": "NeuroMind Starter Reference (emerging research overview)",
        "url": "https://www.alz.org/",
        "year": 2024,
        "pub_types": ["Review", "Preliminary Study"],
        "diseases": ["alzheimers", "dementia"],
        "text": (
            "Recent research investigates plasma biomarkers such as phosphorylated tau (p-tau217, "
            "p-tau181), amyloid-beta 42/40 ratio, neurofilament light chain (NfL), and glial "
            "fibrillary acidic protein (GFAP) as lower-cost screening alternatives to amyloid PET "
            "imaging and cerebrospinal fluid testing. While p-tau217 shows promising diagnostic "
            "performance in cohort studies, standardized clinical cutoffs across diverse populations "
            "and primary care validation remain an active area of emerging research."
        ),
    },
    {
        "doc_id": "seed_parkinsons_01",
        "title": "Parkinson's Disease: Motor and Non-Motor Manifestations and Core Therapy",
        "source": "seed_corpus",
        "journal": "NeuroMind Starter Reference (synthesized from NINDS & MedlinePlus summaries)",
        "url": "https://www.ninds.nih.gov/health-information/disorders/parkinsons-disease",
        "year": 2024,
        "pub_types": ["Clinical Overview", "Practice Guideline"],
        "diseases": ["parkinsons"],
        "text": (
            "Parkinson's disease is a progressive movement disorder characterized by the loss of "
            "dopaminergic neurons in the substantia nigra pars compacta and the presence of "
            "intracellular Lewy bodies containing aggregated alpha-synuclein. Cardinal motor "
            "features include bradykinesia, resting tremor, cogwheel or lead-pipe rigidity, and "
            "postural instability. Non-motor symptoms often precede motor onset and include "
            "hyposmia, REM sleep behavior disorder, constipation, autonomic dysfunction, depression, "
            "and late-stage cognitive impairment. Established symptomatic treatment centers on "
            "levodopa combined with a peripheral dopa-decarboxylase inhibitor (carbidopa or "
            "benserazide), dopamine agonists, MAO-B inhibitors (selegiline, rasagiline), and "
            "COMT inhibitors. For selected patients with motor fluctuations or medication-refractory "
            "tremor, deep brain stimulation (DBS) targeting the subthalamic nucleus or globus "
            "pallidus interna provides established benefit. Disease-modifying therapies targeting "
            "alpha-synuclein aggregation remain investigational."
        ),
    },
    {
        "doc_id": "seed_epilepsy_01",
        "title": "Epilepsy Classification, Mechanisms, and Antiseizure Management",
        "source": "seed_corpus",
        "journal": "NeuroMind Starter Reference (synthesized from WHO & NINDS summaries)",
        "url": "https://www.who.int/news-room/fact-sheets/detail/epilepsy",
        "year": 2024,
        "pub_types": ["Clinical Overview", "Practice Guideline"],
        "diseases": ["epilepsy"],
        "text": (
            "Epilepsy is a chronic neurological disorder defined by an enduring predisposition to "
            "generate unprovoked epileptic seizures, resulting from abnormal excessive or synchronous "
            "neuronal network activity driven by excitation-inhibition imbalance (glutamatergic "
            "vs. GABAergic signaling). The International League Against Epilepsy (ILAE) classifies "
            "seizures into focal onset, generalized onset, and unknown onset. First-line evaluation "
            "uses clinical history, electroencephalography (EEG), and brain MRI to identify "
            "structural lesions such as mesial temporal sclerosis or cortical dysplasia. Established "
            "management relies on antiseizure medications (ASMs) tailored to seizure type, such as "
            "levetiracetam, lamotrigine, valproate (avoided in pregnancy when possible), and "
            "carbamazepine. Approximately one-third of patients have drug-resistant epilepsy and "
            "may be evaluated for resective surgery, vagus nerve stimulation, responsive "
            "neurostimulation, or ketogenic diet therapy. Status epilepticus is a medical emergency "
            "requiring rapid benzodiazepine rescue followed by second-line intravenous ASMs."
        ),
    },
    {
        "doc_id": "seed_ms_01",
        "title": "Multiple Sclerosis: Demyelination, Clinical Subtypes, and Immunotherapy",
        "source": "seed_corpus",
        "journal": "NeuroMind Starter Reference (synthesized from NINDS & MedlinePlus summaries)",
        "url": "https://www.ninds.nih.gov/health-information/disorders/multiple-sclerosis",
        "year": 2024,
        "pub_types": ["Clinical Overview", "Practice Guideline"],
        "diseases": ["multiple_sclerosis"],
        "text": (
            "Multiple sclerosis (MS) is an immune-mediated inflammatory demyelinating disease of "
            "the central nervous system affecting oligodendrocytes, myelin sheaths, and axons. "
            "Common clinical presentations include optic neuritis, transverse myelitis, diplopia, "
            "sensory paresthesias, ataxia, spasticity, fatigue, and bladder dysfunction. Phenotypes "
            "include clinically isolated syndrome, relapsing-remitting MS (RRMS), secondary "
            "progressive MS (SPMS), and primary progressive MS (PPMS). Diagnosis follows the "
            "McDonald criteria demonstrating dissemination in space and time using MRI lesions "
            "(periventricular, juxtacortical, infratentorial, spinal cord) and optional CSF "
            "oligoclonal bands. Acute relapses are typically treated with high-dose intravenous "
            "corticosteroids. Established disease-modifying therapies (DMTs) include anti-CD20 "
            "monoclonal antibodies (ocrelizumab, ofatumumab), natalizumab, sphingosine-1-phosphate "
            "receptor modulators (fingolimod, siponimod), fumarates, and interferons. Remyelination "
            "therapies remain under active clinical investigation."
        ),
    },
    {
        "doc_id": "seed_dementia_01",
        "title": "Dementia Syndromes: Differential Diagnosis Across Vascular, Lewy Body, and FTD",
        "source": "seed_corpus",
        "journal": "NeuroMind Starter Reference (synthesized from WHO & NIA summaries)",
        "url": "https://www.who.int/news-room/fact-sheets/detail/dementia",
        "year": 2024,
        "pub_types": ["Clinical Overview", "Practice Guideline"],
        "diseases": ["dementia", "alzheimers", "stroke"],
        "text": (
            "Dementia is an umbrella syndrome describing acquired cognitive decline severe enough "
            "to interfere with independence in daily activities. Major etiologies include "
            "Alzheimer's disease, vascular dementia (secondary to ischemic or hemorrhagic "
            "cerebrovascular injury, often showing stepwise decline and executive dysfunction), "
            "dementia with Lewy bodies (fluctuating cognition, visual hallucinations, parkinsonism, "
            "and marked neuroleptic sensitivity), and frontotemporal dementia (prominent early "
            "behavioral disinhibition or progressive aphasia). Reversible mimics such as vitamin "
            "B12 deficiency, hypothyroidism, depression, normal pressure hydrocephalus, and "
            "medication toxicity must be excluded. Management combines vascular risk-factor "
            "control, non-pharmacological cognitive and caregiver support, safety planning, and "
            "etiology-specific medications where evidence exists."
        ),
    },
    {
        "doc_id": "seed_als_01",
        "title": "Amyotrophic Lateral Sclerosis (ALS): Motor Neuron Pathology and Standard Care",
        "source": "seed_corpus",
        "journal": "NeuroMind Starter Reference (synthesized from NINDS & MedlinePlus summaries)",
        "url": "https://www.ninds.nih.gov/health-information/disorders/amyotrophic-lateral-sclerosis-als",
        "year": 2024,
        "pub_types": ["Clinical Overview", "Practice Guideline"],
        "diseases": ["als"],
        "text": (
            "Amyotrophic lateral sclerosis (ALS) is a fatal neurodegenerative disease marked by "
            "progressive loss of both upper motor neurons (spasticity, hyperreflexia, Babinski "
            "sign) and lower motor neurons (muscle weakness, atrophy, fasciculations). Most cases "
            "are sporadic, while approximately 10 percent are familial, commonly linked to "
            "C9orf72 repeat expansions, SOD1, TARDBP (TDP-43), or FUS mutations. Cytoplasmic "
            "TDP-43 proteinopathy is observed in the vast majority of ALS cases. Diagnosis relies "
            "on clinical exam and electromyography (EMG) after excluding mimics. Established care "
            "is multidisciplinary, integrating riluzole (modest survival benefit), edaravone, "
            "non-invasive ventilation, nutritional support (including gastrostomy when indicated), "
            "and assistive communication. Tofersen is an antisense oligonucleotide approved for "
            "SOD1-associated ALS. Broader gene and neuroprotective therapies remain emerging research."
        ),
    },
    {
        "doc_id": "seed_huntingtons_01",
        "title": "Huntington's Disease: Genetics, Pathogenesis, and Multidisciplinary Care",
        "source": "seed_corpus",
        "journal": "NeuroMind Starter Reference (synthesized from NINDS & MedlinePlus summaries)",
        "url": "https://www.ninds.nih.gov/health-information/disorders/huntingtons-disease",
        "year": 2024,
        "pub_types": ["Clinical Overview", "Practice Guideline"],
        "diseases": ["huntingtons", "dementia"],
        "text": (
            "Huntington's disease is an autosomal dominant neurodegenerative disorder caused by "
            "an expanded CAG trinucleotide repeat in the HTT gene on chromosome 4p16.3, encoding "
            "mutant huntingtin protein with an elongated polyglutamine tract. Repeat lengths of "
            "40 or more are fully penetrant; larger repeat sizes correlate with earlier age of "
            "onset and anticipation (particularly during paternal transmission). Neuropathology "
            "features marked atrophy of the striatum (caudate nucleus and putamen). Clinical "
            "manifestations form a triad of motor dysfunction (chorea, dystonia, impaired gait), "
            "cognitive decline (executive dysfunction progressing to dementia), and psychiatric "
            "symptoms (depression, irritability, apathy). There is currently no established cure "
            "or proven disease-modifying therapy. Established symptomatic treatments include VMAT2 "
            "inhibitors (tetrabenazine, deutetrabenazine, valbenazine) for chorea, alongside "
            "psychiatric, physical, and genetic counseling support. HTT-lowering antisense and gene "
            "therapies remain under clinical investigation with mixed trial results to date."
        ),
    },
    {
        "doc_id": "seed_stroke_01",
        "title": "Stroke and Cerebrovascular Disorders: Acute Management and Secondary Prevention",
        "source": "seed_corpus",
        "journal": "NeuroMind Starter Reference (synthesized from AHA/ASA & WHO summaries)",
        "url": "https://www.ninds.nih.gov/health-information/disorders/stroke",
        "year": 2024,
        "pub_types": ["Practice Guideline", "Clinical Overview"],
        "diseases": ["stroke"],
        "text": (
            "Stroke is an acute neurological deficit caused by interrupted cerebral blood flow. "
            "Approximately 85 percent are ischemic strokes (thrombotic, embolic, or lacunar) and "
            "15 percent are hemorrhagic (intracerebral or subarachnoid hemorrhage). Immediate "
            "non-contrast head CT is mandatory to differentiate ischemic from hemorrhagic stroke "
            "before reperfusion therapy. For eligible acute ischemic stroke patients, established "
            "reperfusion includes intravenous thrombolysis with alteplase or tenecteplase within "
            "standard time windows (typically up to 4.5 hours from last known well) and mechanical "
            "thrombectomy for large vessel occlusion (up to 24 hours in imaging-selected patients). "
            "A transient ischemic attack (TIA) produces brief focal deficits without infarction and "
            "carries high short-term stroke risk requiring urgent evaluation. Secondary prevention "
            "centers on hypertension control, antiplatelet therapy (or anticoagulation for atrial "
            "fibrillation), statins, glycemic management, smoking cessation, and carotid "
            "revascularization when indicated. Neuroprotective agents after stroke remain largely "
            "investigational."
        ),
    },
    {
        "doc_id": "seed_emerging_neuro_01",
        "title": "Emerging Research: Neuroinflammation and Gut-Brain Axis Across Neurodegeneration",
        "source": "seed_corpus",
        "journal": "NeuroMind Starter Reference (emerging research summary)",
        "url": "https://pubmed.ncbi.nlm.nih.gov/",
        "year": 2025,
        "pub_types": ["Preliminary Study", "Hypothesis"],
        "diseases": ["alzheimers", "parkinsons", "multiple_sclerosis", "als"],
        "text": (
            "Preclinical and observational studies increasingly suggest that chronic microglial "
            "activation, complement signaling, blood-brain barrier dysfunction, and microbiome-derived "
            "metabolites may modulate disease progression in Alzheimer's disease, Parkinson's "
            "disease, multiple sclerosis, and ALS. However, causal mechanisms in humans and "
            "clinical efficacy of microbiome- or inflammasome-targeted interventions remain "
            "unproven and represent emerging, uncertain research rather than established standard "
            "of care."
        ),
    },
]


def load_seed_corpus() -> list[DocumentRecord]:
    """Return starter DocumentRecord entries covering all 8 neurological diseases."""
    return [DocumentRecord.from_dict(item) for item in _SEED_ENTRIES]


def load_seed_qa_benchmark() -> list[QAExample]:
    """Return curated grounded neurological QA benchmark questions for evaluation."""
    items = [
        QAExample(
            qa_id="qa_ad_01",
            question="What are the primary neuropathological hallmarks of Alzheimer's disease?",
            reference_answer=(
                "Extracellular amyloid-beta plaques and intracellular neurofibrillary tangles "
                "of hyperphosphorylated tau protein, along with synaptic loss and hippocampal/cortical atrophy."
            ),
            disease="alzheimers",
            expected_keywords=["amyloid-beta", "plaques", "neurofibrillary tangles", "tau", "hippocampus"],
            source_doc_ids=["seed_alzheimers_01"],
            evidence_level="established",
        ),
        QAExample(
            qa_id="qa_ad_02",
            question="Are plasma p-tau217 blood tests fully established for universal primary care screening?",
            reference_answer=(
                "No. While plasma p-tau217 shows promising diagnostic performance in cohorts, "
                "standardized clinical cutoffs across diverse populations and primary care "
                "validation remain emerging research."
            ),
            disease="alzheimers",
            expected_keywords=["p-tau217", "emerging", "validation", "cutoffs"],
            source_doc_ids=["seed_alzheimers_02"],
            evidence_level="emerging_research",
        ),
        QAExample(
            qa_id="qa_pd_01",
            question="Which brain region and protein aggregate characterize Parkinson's disease?",
            reference_answer=(
                "Loss of dopaminergic neurons in the substantia nigra pars compacta and "
                "intracellular Lewy bodies containing aggregated alpha-synuclein."
            ),
            disease="parkinsons",
            expected_keywords=["dopaminergic", "substantia nigra", "lewy bodies", "alpha-synuclein"],
            source_doc_ids=["seed_parkinsons_01"],
            evidence_level="established",
        ),
        QAExample(
            qa_id="qa_ep_01",
            question="What diagnostic tests are first-line for evaluating epilepsy and what defines status epilepticus care?",
            reference_answer=(
                "Clinical history, electroencephalography (EEG), and brain MRI are first-line "
                "evaluations. Status epilepticus is a medical emergency requiring rapid "
                "benzodiazepine rescue followed by second-line intravenous antiseizure medications."
            ),
            disease="epilepsy",
            expected_keywords=["eeg", "mri", "benzodiazepine", "emergency", "antiseizure"],
            source_doc_ids=["seed_epilepsy_01"],
            evidence_level="established",
        ),
        QAExample(
            qa_id="qa_ms_01",
            question="What criteria are used to diagnose multiple sclerosis and what are common DMT classes?",
            reference_answer=(
                "Diagnosis uses the McDonald criteria showing dissemination in space and time "
                "on MRI with optional CSF oligoclonal bands. Common DMTs include anti-CD20 "
                "antibodies (ocrelizumab, ofatumumab), natalizumab, S1P modulators, fumarates, and interferons."
            ),
            disease="multiple_sclerosis",
            expected_keywords=["mcdonald", "oligoclonal", "mri", "ocrelizumab", "anti-cd20"],
            source_doc_ids=["seed_ms_01"],
            evidence_level="established",
        ),
        QAExample(
            qa_id="qa_dem_01",
            question="How does dementia with Lewy bodies differ clinically from vascular dementia?",
            reference_answer=(
                "Dementia with Lewy bodies features fluctuating cognition, visual hallucinations, "
                "parkinsonism, and neuroleptic sensitivity, whereas vascular dementia results "
                "from cerebrovascular injury and often shows stepwise decline and executive dysfunction."
            ),
            disease="dementia",
            expected_keywords=["fluctuating", "hallucinations", "parkinsonism", "cerebrovascular", "stepwise"],
            source_doc_ids=["seed_dementia_01"],
            evidence_level="established",
        ),
        QAExample(
            qa_id="qa_als_01",
            question="Which genes are commonly linked to familial ALS and what drug targets SOD1-associated ALS?",
            reference_answer=(
                "Familial ALS is commonly linked to C9orf72, SOD1, TARDBP (TDP-43), and FUS "
                "mutations. Tofersen is an antisense oligonucleotide approved for SOD1-associated ALS."
            ),
            disease="als",
            expected_keywords=["c9orf72", "sod1", "tdp-43", "tofersen"],
            source_doc_ids=["seed_als_01"],
            evidence_level="established",
        ),
        QAExample(
            qa_id="qa_hd_01",
            question="What genetic mutation causes Huntington's disease and what drugs are used for chorea?",
            reference_answer=(
                "An expanded CAG trinucleotide repeat (40+ for full penetrance) in the HTT gene "
                "on chromosome 4p16.3. VMAT2 inhibitors such as tetrabenazine, deutetrabenazine, "
                "and valbenazine are established symptomatic treatments for chorea."
            ),
            disease="huntingtons",
            expected_keywords=["cag", "htt", "vmat2", "tetrabenazine", "chorea"],
            source_doc_ids=["seed_huntingtons_01"],
            evidence_level="established",
        ),
        QAExample(
            qa_id="qa_str_01",
            question="Why is immediate non-contrast head CT mandatory in suspected acute stroke?",
            reference_answer=(
                "To differentiate ischemic stroke from hemorrhagic stroke before giving "
                "reperfusion therapy such as intravenous thrombolysis (alteplase or tenecteplase)."
            ),
            disease="stroke",
            expected_keywords=["ischemic", "hemorrhagic", "thrombolysis", "alteplase", "tenecteplase"],
            source_doc_ids=["seed_stroke_01"],
            evidence_level="established",
        ),
        QAExample(
            qa_id="qa_em_01",
            question="Is gut-brain microbiome therapy an established cure for neurodegeneration?",
            reference_answer=(
                "No. Evidence on microbiome- or inflammasome-targeted interventions in "
                "neurodegenerative diseases remains emerging and unproven, largely preclinical or observational."
            ),
            disease="parkinsons",
            expected_keywords=["emerging", "unproven", "preclinical", "observational"],
            source_doc_ids=["seed_emerging_neuro_01"],
            evidence_level="emerging_research",
        ),
    ]
    return items
