NODE_TEXT_KEYS = {
    "biology": {"paper": ["title","abstract","label","year"], "author": ["name"], "venue": ["name"]},
    "chemistry": {"paper": ["title","abstract","label","year"], "author": ["name"], "venue": ["name"]},
    "materials_science": {"paper": ["title","abstract","label","year"], "author": ["name"], "venue": ["name"]},
    "medicine": {"paper": ["title","abstract","label","year"], "author": ["name"], "venue": ["name"]},
    "physics": {"paper": ["title","abstract","label","year"], "author": ["name"], "venue": ["name"]},
    "dblp": {"paper": ["title", "abstract", "keywords", "lang","year"], "author": ["name", "organization"], "venue": ["name"]},
    "amazon": {"brand": ["name"],"item": ["category","description","img","price","title"]
},
    "biomedical": {
        "Anatomy": ["name"],
        "Biological_Process": ["name"],
        "Cellular_Component": ["name"],
        "Compound": ["name"],
        "Disease": ["name"],
        "Gene": ["name"],
        "Molecular_Function": ["name"],
        "Pathway": ["name"],
        "Pharmacologic_Class": ["name"],
        "Side_Effect": ["name"],
        "Symptom": ["name"],
    },
        "legal": {
        "opinion": ["plain_text"],
        "opinion_cluster": ["syllabus", "attorneys","case_name","judges"],
        "docket": ["pacer_case_id", "case_name"],
        "court": ["full_name", "citation_string", "start_date", "end_date"],
    },
    "goodreads": {
        "book": ["title","country_code","description","format","genres","is_ebook","language_code","num_pages","popular_shelves","publication_year",],
        "author": ["name"],
        "publisher": ["name"],
        "series": ["title", "description"],
    },
}

NODE_NUMS = {
    "biology": 4319425,
    "chemistry":4571309,
    "materials_science":3242379,
    "medicine": 6991590,
    "physics": 2762144,
    "dblp": 11453104,
    "amazon": 9540884,
    "biomedical": 47031,
    "legal": 27511971,
    "goodreads":3784086,
}

EDGE_TEXT_KEYS = {
    "biomedical": {
    "GENE_PARTICIPATES_BIOLOGICAL_PROCESS": 1119008,
    "ANATOMY_EXPRESSES_GENE": 1052814,
    "GENE_INTERACTS_GENE": 294328,
    "COMPOUND_CAUSES_SIDE_EFFECT": 277888,
    "GENE_REGULATES_GENE": 265672,
    "ANATOMY_DOWNREGULATES_GENE": 204480,
    "ANATOMY_UPREGULATES_GENE": 195696,
    "GENE_PARTICIPATES_MOLECULAR_FUNCTION": 194444,
    "GENE_PARTICIPATES_PATHWAY": 168744,
    "GENE_PARTICIPATES_CELLULAR_COMPONENT": 147132,
    "GENE_COVARIES_GENE": 123380,
    "COMPOUND_DOWNREGULATES_GENE": 42204,
    "COMPOUND_UPREGULATES_GENE": 37512,
    "DISEASE_ASSOCIATES_GENE": 25246,
    "COMPOUND_BINDS_GENE": 23142,
    "DISEASE_UPREGULATES_GENE": 15462,
    "DISEASE_DOWNREGULATES_GENE": 15246,
    "COMPOUND_RESEMBLES_COMPOUND": 12972,
    "DISEASE_LOCALIZES_ANATOMY": 7204,
    "DISEASE_PRESENTS_SYMPTOM": 6714,
    "PHARMACOLOGIC_CLASS_INCLUDES_COMPOUND": 2058,
    "COMPOUND_TREATS_DISEASE": 1510,
    "DISEASE_RESEMBLES_DISEASE": 1086,
    "COMPOUND_PALLIATES_DISEASE": 780
  },
  "physics": {
    "CITED_BY": 18817355,
    "REFERENCE": 18817355,
    "PAPER": 14852653,
    "AUTHOR": 13482670,
    "VENUE": 1369983
  },
  "medicine": {
    "PAPER": 17589043,
    "AUTHOR": 14942938,
    "CITED_BY": 12661657,
    "REFERENCE": 12661657,
    "VENUE": 2646105
  },
  "materials_science": {
    "CITED_BY": 14602443,
    "REFERENCE": 14602443,
    "PAPER": 7798019,
    "AUTHOR": 6460288,
    "VENUE": 1337731
  },
  "goodreads": {
    "SIMILAR_BOOKS": 16809717,
    "BOOK": 5847521,
    "AUTHOR": 3318768,
    "PUBLISHER": 1706293,
    "SERIES": 822460
  },
  "dblp": {
    "CITED_BY": 32720016,
    "REFERENCE": 32720016,
    "PAPER": 22111279,
    "AUTHOR": 16859542,
    "VENUE": 5251737
  },
  "amazon": {
    "ALSO_BOUGHT_ITEM": 158057840,
    "ALSO_VIEWED_ITEM": 105132499,
    "BUY_AFTER_VIEWING_ITEM": 6783123,
    "BOUGHT_TOGETHER_ITEM": 6125057,
    "BRAND": 1727215,
    "ITEM": 1727215
  },
  "chemistry": {
    "CITED_BY": 20499908,
    "REFERENCE": 20499908,
    "PAPER": 9791319,
    "AUTHOR": 7941363,
    "VENUE": 1849956
  },
  "biology": {
    "CITED_BY": 29148006,
    "REFERENCE": 29148006,
    "PAPER": 10502893,
    "AUTHOR": 8914115,
    "VENUE": 1588778
  },
    "legal": {
    "CITED_BY": 29304612,
    "REFERENCE": 29304612,
    "OPINION_CLUSTER": 18554018,
    "DOCKET": 17917750,
    "OPINION": 9592141,
    "COURT": 8955873
  }


}
