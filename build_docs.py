from pathlib import Path
from docx import Document
from docx.shared import Pt,Inches,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
p=Path(__file__).parent
d=Document();s=d.sections[0];s.top_margin=s.bottom_margin=Inches(.75);s.left_margin=s.right_margin=Inches(.8)
for n in ['Normal','Title','Heading 1','Heading 2']:
 t=d.styles[n];t.font.name='Calibri';t.font.size=Pt(11 if n=='Normal' else 24 if n=='Title' else 16 if n=='Heading 1' else 12);t.font.color.rgb=RGBColor.from_string('18384C');t.paragraph_format.space_after=Pt(6)
d.add_heading('CREDIX',0);d.add_paragraph('CREDIT RISK & CREDIT DERIVATIVES INTELLIGENCE | Day 51/60',style='Subtitle')
d.add_paragraph('Business requirements • Reference valuation 21 December 2026 • Synthetic research only')
d.add_heading('1. Purpose and scope',1);d.add_paragraph('Institutional research workspace for borrower creditworthiness, facility loss, credit derivatives, counterparty exposure and correlated portfolio loss. Finance supplies transparent mathematical references; Data Science implements and tests independent application engines. No automated credit approval, order execution, regulatory capital or accounting certification.')
d.add_heading('2. Functional requirements and acceptance',1)
modules=[
('Borrower and credit scoring','Borrower ID; debt, EBITDA, DSCR, DPD, utilisation; training split','Ratios, PD, rating, score, held-out metrics','Use train-only preprocessing, no outcome features; threshold and calibration visible.'),
('Facility / ECL','Facility ID, drawn/undrawn, CCF, collateral, EIR, maturity, stage; macro weights','EAD, LGD, EL, 12m/lifetime ECL, allowance bridge','Facility keys unique; scenario weights sum 1, stages fixed in stress; reconcile to portfolio.'),
('Merton model','Positive equity price, equity vol, debt barrier, r, physical drift, T','Asset value/vol, DD, physical and risk-neutral PD','Log solver residual <1e-7; no fabricated convergence.'),
('Hazard / CDS','Entity, tenor, spread, recovery, curve; coupon, notional, frequency and direction','Hazard, survival, risky PV01, legs, par quote, upfront, MTM, sensitivities','Rebootstrap tenor quotes; residual <1e-10; buyer/seller symmetry, invalid input handling.'),
('Rating migration','Rating transition matrix, horizon','Upgrade/downgrade, default, expected default loss proxy','Rows sum to 1; default absorbing; matrix power consistency.'),
('Portfolio risk','Borrower PD and aggregate EAD×LGD, latent rho, paths and seed','Distribution, EL, UL, VaR, ES, capital proxy, HHI, tail allocation','100k reference paths; coherent borrower flags; compare statistical tolerances.'),
('Counterparty / CVA','Netting set, trade MTM proxy, collateral, recovery, pricing hazard and curve','Current exposure, EE, PFE, EPE, CVA, forced default exposure','No unrelated netting; CVA reconciles by dates.'),
('Stress lab','Scenario ID or editable shock vector','Credit EL/ECL, CDS MTM, CVA, risk statistics and changes','Keep physical/pricing separate; clamp bounded parameters, report scenario scope.'),
('Validation and export','Reference test ID, inputs, expected, tolerance','Actual, status, error, export','Application status pending until executed; CSVs retain units and IDs.')]
for i,(name,inputs,outputs,ac) in enumerate(modules,1):
 d.add_heading(f'2.{i} {name}',2);d.add_paragraph('Inputs: '+inputs);d.add_paragraph('Outputs: '+outputs);d.add_paragraph('Acceptance: '+ac)
d.add_heading('3. Calculation and integration contracts',1)
for line in (p/'technical_handoff.md').read_text().splitlines():
 if line.startswith('## '):d.add_heading(line[3:],2)
 elif line.strip() and not line.startswith('# '):d.add_paragraph(line)
d.add_heading('4. Data and validation controls',1);d.add_paragraph('1,200 borrowers, 2,400 facilities, 120 CDS, 40 counterparties and 16 portfolio scenarios. All amounts INR million; decimals unless bps explicitly specified. The 2,145 reference cases are documented in financial_validation.xlsx and validation_cases.csv; app results pending. Required data types, sample values, missing counts and units are in data_dictionary.xlsx. Equations and acceptance tolerances are in methodology.md and numerical_solver_contract.md.')
d.add_heading('5. Non-functional requirements',1);d.add_paragraph('Deterministic seeds, no sensor or live data dependency; export CSV metadata; reject malformed inputs with actionable messages; handle solver nonconvergence explicitly; provide progressive simulation status; use clear labels for physical versus risk-neutral values; enforce read-only educational data and no user credit decisions.')
d.save(p/'business_requirements.docx')
