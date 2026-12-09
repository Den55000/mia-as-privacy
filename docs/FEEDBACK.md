Dear Denys Verich,

Please find attached the peer review for your RePeT seminar report. You can also check the review online on the EasyChair website.

We hope this review will help you improve your final report.

Best regards,
Isabel Wagner (on behalf of the entire RePeT team)

SUBMISSION: 5
TITLE: Can We Trust Membership Inference Attacks to Measure Privacy?

----------------------- REVIEW 1 ---------------------

SUBMISSION: 5
TITLE: Can We Trust Membership Inference Attacks to Measure Privacy?

----------- Summary -----------
The report explains Wang et al. (CCS 2025) to readers new to membership inference attacks (MIAs). It first introduces the setting, shadow models, evaluation at a fixed low FPR, the Jaccard index and two attacks (LOSS and LiRA). It then presents the paper’s findings: the same attack run with different random seeds flags largely different members, and different attacks also flag different members. An ensemble of runs and attacks detects about five times more members at 0.1% FPR on CIFAR-10 than the best single attack. Finally, the report describes a reproduction plan, two bugs in the authors’ code and a first smoke test, and places the paper in related work.

++ The motivating examples and the leaked-exam analogy, which is reused in the paper, make the concepts easy to understand. The boxes also help.
++ The paper is read critically, e.g. the note that the paper’s “low FPR (0.1)” means 10% (Sec. 3), and the limitations discussed in the conclusion.
-- The report exceeds the page limit, mainly because of Section 4.
-- Some key notions are introduced too briefly or not at all (e.g. IN/OUT, majority vote).
-- A few statements are inconsistent or not well supported, and some figures are hard to read.
----------- Clarity -----------
1. Length and Section 4. The report is about 15.5 pages without references, above the 10–12 page limit. Section 4 (about 4.5 pages) is mostly the plan for the programming project (budget, stages, smoke test), which was not required for this submission and makes the paper heavier to read. I suggest condensing it, but only keeping the two Augmentation bugs (Sec. 4.3), which matter for the paper’s results.

2. The setting (p. 2). It is not clear what “the same distribution” refers to, because it has no antecedent. A concrete example would help.

3. Why AUC is not enough (p. 3). The key idea is that an attack that flags few members but is almost always right is more dangerous than one that is often wrong. This comes across best in the final HIV example, while the rest of the paragraph feels overcomplicated. I suggest opening the paragraph with the example. Also, the operational definition of TPR at low FPR (choose τ so that FPR = 0.1%, then read the TPR) only comes in the next paragraph. Moving it earlier would make the paragraph easier to follow.

4. Comparing sets of detected members (p. 3). It would help to explain what a low J means and to point to where J is used later (Sec. 3.1 and 3.2).

5. “LiRA fixes this” (p. 4). “This” (the global threshold of LOSS) is separated from its antecedent by Table 1 and a page break, so it is hard to connect. “Fixes” is also an overstatement: LiRA mitigates the problem.

6. Fig. 2 (p. 5). IN and OUT are defined only in a parenthesis on p. 4. I suggest defining them explicitly and repeating the definition in the caption. It would also help to say that the two panels show distributions over different things: on the left, the target model’s loss over all points; on the right, the loss of one point across many shadow models.

7. Fig. 8 (p. 9) is too small to read. Making it larger would help.
----------- Soundness -----------
Overall the report is technically accurate. The background is mostly sufficient to follow the main part, with these exceptions:

1. Black-box vs shadow models (p. 2). The attacker cannot see the weights, yet the shadow models have “the same architecture and training procedure” as the target. That is an extra assumption and should be stated. The text also does not say why shadow models reveal anything about the target. 

2. Majority vote (p. 8). It is not defined, although the results in Table 2 depend on it.

3. Shadow model training (p. 8). The argument by elimination is implicit and should be made explicit: fixing the weights barely changes consistency, so the weights are not the main cause, so the remaining sources (data split and shuffling) are.
----------- Scholarship -----------
The related work (Sec. 5) is short, recent and well chosen, and each work is clearly discussed against Wang et al. All seven attacks are cited from their original papers. Some remarks on the bibliography:

1. Conference entries lack the location, which the course guidelines ask for (e.g. Wang et al., CCS 2025, Taipei).

2. Nasr et al. (2023) is cited as an arXiv preprint, but it was published at ICLR 2025 (as “Scalable Extraction of Training Data from Aligned, Production Language Models”).

3. On p. 14, “Wang et al. (2025, Sec. 4.6) (Section 3.5)” has two consecutive parentheses.
----------- Minor comments -----------
1. Hidden text in the PDF (pp. 6–9). When selecting the empty space around the figures, text from the original paper appears.

2. “Reproduced from Wang et al.” (Figs. 3–6 and 8). In a report written in a course about reproducing experiments it can be read as “I reproduced these results”. “Taken from” or “Source:” would avoid the ambiguity.

3. The first “My reading” box (pp. 6–7) is split across two pages. A descriptive title (e.g. “My reading: why runs disagree”) would also help.

4. Fig. 4 has a leftover sub-caption “(a) CIFAR-10” without a (b).
----------- Overall evaluation -----------
SCORE: 1 (5)
----- TEXT:
The report is accurate, well motivated and accessible to the course audience. It goes beyond a summary: it reads the paper critically and claims to have found two real bugs in the authors’ code. In its current state, however, it exceeds the 10–12 page limit by about three pages, mainly because of the reproduction plan in Section 4. Several key notions in the background are explained too briefly or not at all, and there are a few inconsistencies and figure issues. All of these can be fixed for the final version. With the changes described addressed, I might consider the report a 5.5 or 6.

