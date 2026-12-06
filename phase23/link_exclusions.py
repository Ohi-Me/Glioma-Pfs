"""Hand-verified corrections to the drug -> randomized-report linkage (checked against the source reports, 2026-12-05).
Used by analyse.py, arms_analyse.py, r5_analyses.py and ../extended/robustness.py.
DROP_REPORTS: reports that are not primary reports of a randomized glioma trial; removed from the linkage.
DROP_LINKS: (agent, PMID) pairs where the agent was not the treatment under test; the report stays for its other agents."""
DROP_REPORTS = {
    '26659583': 'randomized trial in meningioma, not glioma',
    '28534153': 'secondary report of CABARET (health-related quality of life); primary report 26130744 is linked',
    '28678383': 'secondary report of CABARET (early MRI); primary report 26130744 is linked',
    '34863458': 'secondary report of CABARET (neurocognitive testing); primary report 26130744 is linked',
    '28655794': 'pooled retrospective analysis of phase II trials, not a randomized trial report',
}
DROP_LINKS = {
    ('fotemustine', '26951379'): 'reference arm of the non-comparative AVAREG trial; primary endpoint 6-month overall survival, no efficacy comparison',
    ('hydroxyurea', '19688297'): 'backbone in both arms; imatinib was the treatment under test',
    ('cyclophosphamide', '30157683'): 'immune adjuvant of the ERC1671 vaccine; interim report (4 vs 4 patients) without a primary-endpoint result',
    ('cediranib', 'PMC4217822'): 'backbone in both arms (cediranib plus gefitinib vs cediranib plus placebo); gefitinib was the treatment under test',
}


def keep_report(pmid):
    return str(pmid) not in DROP_REPORTS


def drop_agents(pmid, agents):
    """Remove agents whose link to this report is not a test of that agent."""
    return {a for a in agents if (str(a).lower(), str(pmid)) not in DROP_LINKS}
