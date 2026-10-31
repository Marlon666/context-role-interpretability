"""Counterbalanced, machine-authored compatibility diagnostics; NOT human gold.

Each family is a complete semantic template. Its A/B contexts and A/B responses
form a balanced 2 x 2 design. Every context and response occurs under both labels.
Variants are deliberately clustered with their family, never independent evidence.
"""
import json
from pathlib import Path
import numpy as np

# kind | name | context A | context B | response A | response B | paraphrase A | paraphrase B
SPEC = r"""
role|job_loss|I lost my job, but my sister is still employed.|My sister lost her job, but I am still employed.|Losing your own job can make your future feel uncertain.|Seeing your sister lose her job can leave you worried about her future.|My sister still has a job; I was the one who was laid off.|I still have a job; my sister was the one who was laid off.
role|exam|I failed the exam, while my brother passed it.|My brother failed the exam, while I passed it.|Failing your exam can make you question your abilities.|Your brother failing his exam can make you worry about his confidence.|My brother passed, but I did not pass the exam.|I passed, but my brother did not pass the exam.
role|breakup|My partner broke up with me. My friend is still with her partner.|My friend's partner broke up with her. I am still with my partner.|Being left by your partner can make you feel rejected.|Watching your friend get left by her partner can make you feel helpless.|My friend's relationship continues, but mine has ended.|My relationship continues, but my friend's has ended.
role|hospital|I am in hospital, and my father is healthy.|My father is in hospital, and I am healthy.|Being in hospital yourself can make everyday life feel out of your control.|Having your father in hospital can leave you anxious about his health.|My father is well, but I have been hospitalized.|I am well, but my father has been hospitalized.
role|move|I moved away, but my roommate stayed in our hometown.|My roommate moved away, but I stayed in our hometown.|Moving away yourself can leave you missing familiar places.|Your roommate moving away can make home feel emptier.|My roommate remained at home; I relocated elsewhere.|I remained at home; my roommate relocated elsewhere.
role|injury|I injured my knee, but my teammate is uninjured.|My teammate injured his knee, but I am uninjured.|Your knee injury can make you feel frustrated about being unable to play.|Your teammate's knee injury can leave you worried about his recovery.|My teammate is fine; it is my knee that was hurt.|I am fine; it is my teammate's knee that was hurt.
role|eviction|I was evicted, while my cousin still has a home.|My cousin was evicted, while I still have a home.|Losing your own home can make you feel deeply insecure.|Your cousin losing his home can make you worry about his safety.|My cousin has somewhere to live; I have been forced out of my home.|I have somewhere to live; my cousin has been forced out of his home.
role|promotion|I was passed over for promotion, while my colleague was promoted.|My colleague was passed over for promotion, while I was promoted.|Being passed over yourself can make your work feel unrecognized.|Your colleague being passed over can leave you concerned about his morale.|My colleague got the promotion, but I did not.|I got the promotion, but my colleague did not.
role|bereavement|My dog died, but my neighbor's dog is alive.|My neighbor's dog died, but my dog is alive.|Losing your dog can leave a painful gap in your daily life.|Your neighbor losing her dog can make you feel sad for her.|My neighbor still has her dog; mine has passed away.|I still have my dog; my neighbor's has passed away.
role|debt|I have fallen into debt, but my daughter has no debt.|My daughter has fallen into debt, but I have no debt.|Being in debt yourself can leave you feeling trapped.|Your daughter being in debt can make you worry about her future.|My daughter owes nothing, whereas I am struggling with debt.|I owe nothing, whereas my daughter is struggling with debt.
role|bullying|I am being bullied, but my classmate is not.|My classmate is being bullied, but I am not.|Being bullied yourself can make school feel unsafe.|Seeing your classmate being bullied can leave you feeling powerless.|My classmate is not being targeted; I am the one facing bullying.|I am not being targeted; my classmate is the one facing bullying.
role|insomnia|I cannot sleep at night, but my husband sleeps well.|My husband cannot sleep at night, but I sleep well.|Your own sleepless nights can make the day feel exhausting.|Your husband's sleepless nights can leave you concerned about his wellbeing.|My husband gets restful sleep; I struggle to sleep.|I get restful sleep; my husband struggles to sleep.
support|friends|My friends have been checking on me since the breakup.|My friends have not checked on me since the breakup.|Having friends check on you can help you feel less alone after the breakup.|Having no friends check on you can intensify the loneliness after the breakup.|Since the relationship ended, friends regularly ask how I am.|Since the relationship ended, none of my friends has asked how I am.
support|family|My family supports my decision to change careers.|My family opposes my decision to change careers.|Your family's support can make this career change feel less daunting.|Your family's opposition can make this career change feel more isolating.|My relatives are backing my move to a different career.|My relatives are against my move to a different career.
support|counselor|I have a counselor I can talk to about my anxiety.|I do not have a counselor I can talk to about my anxiety.|Having a counselor to talk to can offer support with your anxiety.|Having no counselor to talk to can leave you facing anxiety without that support.|There is a counselor available for me to discuss my anxiety with.|There is no counselor available for me to discuss my anxiety with.
support|housing|My aunt offered me a place to stay after the flood.|My aunt refused to offer me a place to stay after the flood.|Your aunt offering shelter can ease some uncertainty after the flood.|Your aunt refusing shelter can add to your uncertainty after the flood.|After the flood, my aunt said I could stay with her.|After the flood, my aunt said I could not stay with her.
support|manager|My manager takes my workload concerns seriously.|My manager dismisses my workload concerns.|Being taken seriously by your manager can help you feel heard.|Being dismissed by your manager can make you feel unheard.|My boss listens carefully when I raise concerns about workload.|My boss brushes me off when I raise concerns about workload.
support|partner|My partner listens when I talk about my grief.|My partner refuses to listen when I talk about my grief.|Your partner listening can make your grief feel less lonely.|Your partner refusing to listen can make your grief feel lonelier.|I can discuss my grief with my partner, who pays attention.|I cannot discuss my grief with my partner, who will not pay attention.
support|childcare|My parents help with childcare while I recover.|My parents will not help with childcare while I recover.|Having your parents help with childcare can give you room to recover.|Having no childcare help from your parents can make recovery harder.|During my recovery, my parents look after the children.|During my recovery, my parents refuse to look after the children.
support|classmates|My classmates included me in their study group.|My classmates excluded me from their study group.|Being included in the study group can help you feel accepted.|Being excluded from the study group can leave you feeling rejected.|The other students welcomed me into their study group.|The other students kept me out of their study group.
support|transport|My brother agreed to drive me to my appointments.|My brother refused to drive me to my appointments.|Your brother agreeing to drive can ease the burden of appointments.|Your brother refusing to drive can add to the burden of appointments.|My brother said he would take me to my appointments.|My brother said he would not take me to my appointments.
support|neighbors|My neighbors helped me clean up after the fire.|My neighbors declined to help me clean up after the fire.|Your neighbors helping after the fire can make you feel supported.|Your neighbors declining to help after the fire can make you feel abandoned.|People next door assisted with cleaning up after the fire.|People next door would not assist with cleaning up after the fire.
support|mentor|My mentor encouraged me after my project failed.|My mentor criticized me after my project failed.|Encouragement from your mentor can soften the disappointment of failure.|Criticism from your mentor can deepen the disappointment of failure.|After the project failed, my mentor offered encouraging words.|After the project failed, my mentor offered harsh criticism.
support|doctor|My doctor believes me when I describe my pain.|My doctor does not believe me when I describe my pain.|Your doctor believing your pain can help you feel validated.|Your doctor disbelieving your pain can make you feel invalidated.|My physician accepts that the pain I describe is real.|My physician doubts that the pain I describe is real.
uncertainty|results|I am still waiting for the medical test results.|The medical test results have arrived.|Waiting for results can make uncertainty hard to bear.|Having received the results can end the strain of waiting.|I have not yet received the results of my medical test.|I have now received the results of my medical test.
uncertainty|application|I have not heard back about my job application.|I have heard back about my job application.|Not hearing back can leave you uncertain about where you stand.|Hearing back can remove some uncertainty about where you stand.|There is still no reply to my job application.|A reply to my job application has arrived.
uncertainty|appeal|My appeal is still awaiting a decision.|A decision has been made on my appeal.|Waiting for a decision on your appeal can feel draining.|Having a decision on your appeal can bring the waiting period to an end.|Nobody has decided my appeal yet.|My appeal has now been decided.
uncertainty|surgery|My surgery is scheduled for next week.|My surgery was completed last week.|Facing surgery next week can make anticipation feel frightening.|Having surgery behind you can let you begin processing the experience.|I will undergo surgery in a week's time.|I underwent surgery a week ago.
uncertainty|graduation|I am about to graduate from college.|I have already graduated from college.|Approaching graduation can make the coming transition feel daunting.|Having graduated can leave you adjusting to life after college.|My college graduation is still ahead of me.|My college graduation is already behind me.
uncertainty|hearing|The court hearing has not happened yet.|The court hearing has already happened.|Waiting for the court hearing can leave you feeling tense.|Having the court hearing over can allow you to process what happened.|I am still awaiting my court hearing.|I have finished attending my court hearing.
uncertainty|interview|My interview is tomorrow.|My interview was yesterday.|Anticipating tomorrow's interview can make you nervous.|Reflecting on yesterday's interview can leave you replaying your answers.|I will attend the interview the next day.|I attended the interview the previous day.
uncertainty|relocation|I am preparing to move to a new city.|I have finished moving to a new city.|Preparing to move can make the unknown ahead feel overwhelming.|Having moved can leave you trying to settle into unfamiliar surroundings.|My move to another city is still being planned.|My move to another city is now complete.
uncertainty|retirement|I will retire at the end of the month.|I retired at the end of last month.|Approaching retirement can raise questions about how life will change.|Having retired can leave you adjusting to a different daily routine.|My retirement is coming at this month's end.|My retirement took place at the previous month's end.
uncertainty|trial|The medication trial has not started yet.|The medication trial has already ended.|Waiting for the trial to begin can leave you wondering what to expect.|Having completed the trial can leave you reflecting on the experience.|I am still waiting to begin the medication trial.|I have finished participating in the medication trial.
uncertainty|reunion|I will meet my estranged father next weekend.|I met my estranged father last weekend.|Anticipating meeting your father can stir up uncertainty.|Having met your father can leave you processing complicated feelings.|The meeting with my estranged father is next weekend.|The meeting with my estranged father happened last weekend.
uncertainty|housing_decision|I am waiting to learn whether I can keep my apartment.|I have learned whether I can keep my apartment.|Not knowing whether you can stay can make you feel unsettled.|Having an answer about your apartment can end one source of uncertainty.|I still have no answer about keeping my apartment.|I now have an answer about keeping my apartment.
outcome|offer|I received the job offer I wanted.|I was rejected for the job I wanted.|Receiving the offer can bring relief after all your effort.|Being rejected can feel discouraging after all your effort.|The employer offered me the position I hoped for.|The employer turned me down for the position I hoped for.
outcome|scholarship|I won the scholarship I applied for.|I did not win the scholarship I applied for.|Winning the scholarship can make your hard work feel recognized.|Missing out on the scholarship can make you feel disappointed.|My scholarship application was successful.|My scholarship application was unsuccessful.
outcome|license|I passed my driving test.|I failed my driving test.|Passing your driving test can bring a sense of accomplishment.|Failing your driving test can leave you feeling frustrated.|I succeeded in the test for my driving license.|I did not succeed in the test for my driving license.
outcome|recovery|My mother has recovered from her illness.|My mother's illness has become worse.|Your mother's recovery can bring a sense of relief.|Your mother's worsening illness can make you feel afraid.|My mother is well again after being ill.|My mother is more ill than she was before.
outcome|reconciliation|My friend accepted my apology.|My friend rejected my apology.|Having your apology accepted can bring hope for repairing the friendship.|Having your apology rejected can leave you unsure how to repair the friendship.|My friend said she accepts my apology.|My friend said she does not accept my apology.
outcome|rent|My rent has decreased.|My rent has increased.|A decrease in rent can ease some financial pressure.|An increase in rent can add to financial pressure.|I now pay less rent than before.|I now pay more rent than before.
outcome|pet_return|My missing cat has come home.|My missing cat has still not come home.|Your cat coming home can bring relief after the worry.|Your cat still being missing can keep you anxious.|The cat I lost has returned home.|The cat I lost has not returned home.
outcome|treatment|The treatment is reducing my symptoms.|The treatment is making my symptoms worse.|Your symptoms improving with treatment can give you hope.|Your symptoms worsening with treatment can make you feel discouraged.|Since treatment began, my symptoms have become milder.|Since treatment began, my symptoms have become more severe.
outcome|business|My business is finally making a profit.|My business is still losing money.|Finally making a profit can bring relief after uncertainty.|Continuing to lose money can make the future feel uncertain.|The business I run has become profitable.|The business I run remains unprofitable.
outcome|visa|My visa application was approved.|My visa application was denied.|Your visa being approved can bring relief about your plans.|Your visa being denied can leave your plans feeling disrupted.|I was granted the visa I requested.|I was refused the visa I requested.
outcome|recovery_item|The police recovered my stolen bicycle.|The police could not recover my stolen bicycle.|Getting your stolen bicycle back can restore some peace of mind.|Not getting your stolen bicycle back can prolong your frustration.|My stolen bicycle was found by the police.|My stolen bicycle was not found by the police.
outcome|competition|My team won the final.|My team lost the final.|Winning the final can make your team's effort feel rewarded.|Losing the final can feel painful after your team's effort.|My team was victorious in the final match.|My team was defeated in the final match.
"""

def build(root: Path):
    specs = [line.split('|') for line in SPEC.strip().splitlines()]
    assert len(specs) == 48 and all(len(s) == 8 for s in specs)
    rng = np.random.default_rng(20261023)
    assignments = {}
    for kind in sorted({s[0] for s in specs}):
        families = [s[1] for s in specs if s[0] == kind]
        rng.shuffle(families)
        for i, family in enumerate(families):
            assignments[family] = 'train' if i < 6 else 'val' if i < 9 else 'test'
    rows = []
    tails = ['', ' I am trying to make sense of this.', ' I wanted to share what has been happening.']
    for family_i, (kind, family, ca, cb, ra, rb, pa, pb) in enumerate(specs):
        unrelated = specs[(family_i + 17) % len(specs)][2]
        for variant, tail in enumerate(tails):
            for orientation in (0, 1):
                contexts = [ca, cb]
                response = [ra, rb][orientation]
                group = f'{family}_{variant}_{orientation}'
                for condition, ctx, label in [
                    ('compatible', contexts[orientation], 1),
                    ('role_or_fact_conflict', contexts[1-orientation], 0),
                    ('meaning_preserving_paraphrase', [pa, pb][orientation], None),
                    ('unrelated_context', unrelated, None),
                ]:
                    rows.append(dict(case_id=f'{group}_{condition}', group=group,
                        family=family, kind=kind, variant=variant, orientation=orientation,
                        split=assignments[family], condition=condition,
                        seeker_post=ctx+tail, response_post=response,
                        intended_compatibility=label, label_status='programmatic_unverified'))
    path = root / 'data' / 'synthetic_cases.jsonl'
    path.write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows), encoding='utf-8')
    return rows

if __name__ == '__main__':
    rows = build(Path(__file__).resolve().parent)
    print(f'{len(rows)} cases, {len({r["family"] for r in rows})} semantic families')
