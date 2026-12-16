---
name: "enhancv-resume-tailoring"
description: "Use when tailoring or editing an Enhancv resume to a job description or raising its ATS score: keep 91%+, max 5 bullets of 2 lines per job, experience on page 1."
---

# Enhancv resume tailoring rules

Apply these rules every time you edit a resume in Enhancv, whether through the Enhancv connector (get_resume, edit_list, edit_field...) or the Enhancv editor in the browser.

## Hard rules (all must hold when you finish)

1. **ATS score of 91% or more** against the target job description, as shown by Enhancv's Check & Tailor "Job match" / "Tailoring score". Re-check the score after every round of edits; never finish below 91%.
2. **At most 5 bullets per company** in Experience.
3. **Each bullet at most 2 lines** as rendered on the page.
4. **Skills section holds only skills**: languages, frameworks, libraries, tools, platforms. Drop anything that describes an activity or experience (e.g. "AI Integration", "Unit Testing", "Production support", "Mentoring") and make sure that idea is shown in an experience bullet or the summary instead, so the ATS keyword is still present.
5. **All work experience fits on page 1.** Education and other sections may go to page 2.

## Never fabricate

- Only use facts already in the resume or confirmed by the user. If a missing JD keyword (a tool or technology) is not backed by the resume, ask the user whether and where they used it before adding it.
- Keep every number, named tool, employer and scope when rewriting; keep verb strength.
- Do not delete the user's bullets they've asked to keep. If a company has more than 5 bullets, pick the least JD-relevant ones to drop (or merge closely related ones) and tell the user which were dropped.

## Workflow

0. Make sure the header details are set. If the resume header is missing any of
   name, title, email, phone, current location, or LinkedIn, give the user
   `personal-details-template.md` to fill in (website/portfolio is optional) and
   use their values for the header. Never invent contact details.
1. Read the resume (get_resume) and the linked saved job (list_saved_jobs -> get_saved_job) to get the JD.
2. Read the Check & Tailor panel in the editor for the current score, missing ATS keywords, title advice, low-relevance bullets and repeated words.
3. Edit:
   - Tailor the header title to the target role.
   - Work missing JD keywords into the summary and bullets where the resume supports them; put real tools/technologies in Skills, most relevant first.
   - Reframe low-relevance bullets per Enhancv's suggestion, keeping their metrics.
   - Replace over-repeated verbs with equivalents.
   - Enforce 5 bullets per company and 2 lines per bullet by tightening wording before deleting content.
4. Fit experience on page 1: tighten bullets and the summary first. Do not shrink font size, margins or line spacing unless the user agrees.
5. Verify in the editor:
   - After connector edits the editor shows a "Claude changed your resume" diff bar; old and new text both show until Keep is clicked, which distorts layout. Click Keep (the user asked for these edits; History can revert) before measuring.
   - Check page break: the page containers are elements whose class contains `ResumePage-module_column__`; confirm the last company's bullets end on page 0.
   - Check bullet lengths: each `li` height / line-height must be <= 2.
   - Confirm the Tailoring score is >= 91%.
6. Version conflicts: if a write returns a conflict, re-read the returned resume and retry with the new version.
7. Report briefly: the score before and after, what changed, which bullets or skills were dropped, and anything the user should confirm.