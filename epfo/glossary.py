"""Full forms of EPFO abbreviations, given to the model so that it does not guess them.

Each full form is one the circulars themselves use. Circulars rarely expand these, and a model
asked to explain "DA" in a claim procedure answered "District Administrator".
"""

import re

GLOSSARY = {
    'ACC': 'Additional Central Provident Fund Commissioner',
    'AO': 'Accounts Officer',
    'APFC': 'Assistant Provident Fund Commissioner',
    'COC': 'Certificate of Coverage',
    'CPFC': 'Central Provident Fund Commissioner',
    'CPPS': 'Centralised Pension Payment System',
    'CRO': 'Collaborating Regional Office',
    'DA': 'Dealing Assistant in claims, accounts and office logins; Dearness Allowance only in staff pay matters',
    'DLC': 'Digital Life Certificate',
    'DSC': 'Digital Signature Certificate',
    'ECR': 'Electronic Challan-cum-Return',
    'EO': 'Enforcement Officer',
    'JD': 'Joint Declaration',
    'MAP': 'Manual of Accounting Procedure',
    'MID': 'Member ID',
    'MLC': 'Multi-Location Claim Settlement',
    'OIC': 'Officer-in-Charge',
    'PPO': 'Pension Payment Order',
    'PRO': 'Public Relations Officer',
    'ROC': 'Return of Capital',
    'RPFC': 'Regional Provident Fund Commissioner',
    'SS': 'Section Supervisor',
    'SSA': 'Social Security Assistant for staff; Social Security Agreement for International Workers',
    'SSO': 'Special State Office',
    'TRRN': 'Temporary Return Reference Number',
    'UAN': 'Universal Account Number',
}
_ABBREVIATION = re.compile(r'\b(' + '|'.join(GLOSSARY) + r')s?\b')


def glossary_section(texts):
    """One prompt line for the listed abbreviations that these texts use."""
    used = sorted({a for text in texts for a in _ABBREVIATION.findall(text)})
    return 'Abbreviations: ' + '; '.join(f'{a} = {GLOSSARY[a]}' for a in used) + '.\n' if used else ''
