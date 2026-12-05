"""Prose for G7.Supplement2.Benchmarks (read by build_supplement2.py).

Numbers in the prose were read from the files the builder uses (scored_candidates.json,
retention_metrics.json, swap outputs). Tables are generated, not typed.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ("hotpotqa", "qasper", "multinews", "lcc")
MN_CUT = 330
ANSWER_HEAD = {"hotpotqa": "Answer (verbatim)", "qasper": "Answer (verbatim)",
               "multi_news": "Summary (first lines, verbatim)", "lcc": "Predicted next line (verbatim, as scored)"}

REPO = "https://github.com/moriowen/bdsa-project/blob/main"

COVER = f"""
<div class="cover">
<div class="kicker">CS 6220 Big Data Systems · Final project · Supplement 2</div>
<h1>The other four LongBench benchmarks, example by example</h1>
<div class="sub">HotpotQA, Qasper, MultiNews and LCC under SnapKV, PyramidKV, Ada-SnapKV and HeadKV-R2 at the same 16 MiB cache, with a literature survey</div>
<table style="margin-top:8pt"><tr><td><b>Author</b></td><td>Atharva Mohite (Group 7)</td></tr>
<tr><td><b>Main report</b></td><td><a href="{REPO}/example_level_analysis/final_report/G7.FinalReport.pdf">G7.FinalReport</a> (MultiFieldQA, nine examples)</td></tr>
<tr><td><b>Data and code</b></td><td><a href="{REPO}/example_level_analysis/four_benchmarks">example_level_analysis/four_benchmarks/</a>, <a href="{REPO}/atharva/expF_examples">atharva/expF_examples/</a></td></tr></table>
</div>
<div class="box"><b>What this document adds.</b> The main report analyses nine MultiFieldQA questions. Here I repeat the same analysis on the four other benchmarks of the project. The model, the 16 MiB budget, the code, the selection rule (3 easy, 3 medium, 3 hard), the five-row answer table and the evidence-swap test are the same. Only the questions change. Section 1 is the literature survey: what the authors of the four methods tested, and what I did differently. Section 7 combines all five benchmarks and explains why the four caches behave differently.</div>
<ol class="toc">
<li>Literature survey</li><li>Setup: runs, correctness rules, selection, tests</li><li>HotpotQA</li><li>Qasper</li><li>MultiNews</li><li>LCC (code completion)</li><li>Conclusions across all five benchmarks</li></ol>
"""

LITERATURE = (HERE / "lit_section.html").read_text()

SETUP = """
<h2>2. Setup</h2>
<h3>2.1 The run (Experiment F)</h3>
<ul>
<li><b>Same stack as the main report.</b> Llama-3-8B-Instruct in BF16, KVCache-Factory at commit 94255b6, greedy decoding, the official LongBench prompts and scorers. Every compressed method stores 16 MiB (±0.5%) of key and value tensors after prefill. This gives about 120 prompt tokens per KV head (SnapKV and Ada-SnapKV 128 slots, PyramidKV 117, HeadKV-R2 120, including the 8-token window). FullKV keeps everything.</li>
<li><b>New inputs.</b> For each benchmark I took the eligible inputs (prompt plus output limit at most 8,192 tokens) in a fixed SHA-256 order of their IDs. This order does not look at any answer. HotpotQA has only 29 eligible inputs out of 200, so I ran all 29. For Qasper and LCC I ran 100 inputs (in two jobs of 50), for MultiNews 50.</li>
<li><b>Traces.</b> For every compressed answer, the run saves the kept positions of all 256 (layer, KV head) pairs and the selection score of every candidate token. The retention numbers in this document come from these traces.</li>
<li><b>Where it ran.</b> Georgia Tech PACE ICE, one A100 per job. The pinned CUDA kernel is built for the A100 (sm_80) only.</li>
</ul>
<h3>2.2 Correctness rules (fixed before selection)</h3>
<table>
<tr><th style="width:15%">Benchmark</th><th style="width:16%">Task</th><th>An answer is correct when</th></tr>
<tr><td>HotpotQA, Qasper</td><td>Question answering</td><td>Same rule as MultiFieldQA in the main report: it states every element the reference requires (a paraphrase is fine), names the same entity or value, and adds no claim that contradicts the reference or the document. For Qasper yes/no and "unanswerable" questions, the label must match.</td></tr>
<tr><td>MultiNews</td><td>Summary of several news articles</td><td>For each candidate I wrote 3 to 5 checkpoint facts from the reference summary (main event, people, place or date, key number). A summary is correct if it states the main event, contradicts no checkpoint and repeats no paragraph or heading. Side details that are not in the reference are not checked, but I report invented ones.</td></tr>
<tr><td>LCC</td><td>Next line of code</td><td>The scored line is the same as the reference line, or does the same thing in that context (same call, same variables, same control flow; whitespace and an equivalent spelling such as <code>string</code> for <code>String</code> are allowed).</td></tr>
</table>
<p class="small">The official score (F1, ROUGE-L, edit similarity) is shown in every table. It is not the label: it can reward a wrong answer and punish a right one, as the examples show.</p>
<h3>2.3 Selection and tests</h3>
<ul>
<li><b>Difficulty</b> is the number of compressed methods that are correct: easy 4 of 4, medium 2-3 of 4, hard 0-1 of 4. FullKV is correct on every selected example. When possible, the hard group has one 0-of-4 example and two 1-of-4 examples won by different methods, as in the main report.</li>
<li><b>Evidence</b> is the sentence (or sentences) in the prompt that the correct answer needs. For MultiNews, the same fact often appears in several articles, so I list every copy. "Key words kept" counts the heads that keep at least one token of the answer-critical words in any copy.</li>
<li><b>Evidence-swap test.</b> For each failing (method, example), I rerun the method and, inside its own cache, put the evidence tokens it had dropped in place of its lowest-scoring kept tokens. The cache size does not change. Five controls swap in the same number of random tokens. If the evidence swap fixes the answer and the random swaps do not, the lost evidence caused the failure. If random swaps fix it too, the answer is unstable at this budget, and the test does not show that the evidence is the cause. The first condition reruns the method unchanged and must give the same answer as the analysed run; it did in all 46 cases. Each example shows the result in a small table after its bullets.</li>
</ul>
<p class="small"><b>How to read the tables.</b> "Key words kept" is the share of the 256 (layer, KV head) pairs that keep the key words, then the number of such heads in the early layers 0-9 (of 80), the middle layers 10-21 (of 96) and the late layers 22-31 (of 80). Each compressed head keeps about 120 tokens on average; PyramidKV gives early layers more (up to 213) and late layers less (down to 27); HeadKV-R2 uses a fixed table from 2 to 728 slots per head.</p>
"""

# --------------------------------------------------------------------------- HotpotQA
EXAMPLES = {"hotpotqa": {}, "qasper": {}, "multi_news": {}, "lcc": {}}
BENCH = {}

BENCH["hotpotqa"] = dict(num=3, short="HotpotQA", title="HotpotQA (multi-hop questions over Wikipedia passages)", concl_num=4, intro="""
<p>HotpotQA questions need two facts from two passages. LongBench pads each question with many related Wikipedia passages. Only 29 of the 200 inputs fit in 8,192 tokens, and I ran all of them.</p>
<div class="box warn"><b>Result of the screen: no medium or hard example exists.</b> FullKV is correct on 19 of the 29 questions. On all 19, all four compressed methods are also correct. On the other 10, the compressed methods are wrong too, mostly with the same answer as FullKV. Only 5 of the 29 inputs show any difference between the five answers, and none of these differences changes a label. So at 16 MiB, compression never breaks a HotpotQA question in this sample. I show three easy examples and explain why.</div>
<h3>3.1-3.3 Three easy examples</h3>
""", conclusion="""
<ul>
<li><b>Compression did not change one label in 29 questions.</b> At 16 MiB the four methods are equal on HotpotQA. Experiment A agrees: on its 10 HotpotQA inputs all methods scored exactly as FullKV (F1 55.7).</li>
<li><b>The answers are repeated in the prompt.</b> LongBench builds the HotpotQA context from many passages on the same topics. In E1 "Albert Park" appears 39 times; in E2 "Twelfth Night" appears 21 times. A method can lose most copies and still keep one.</li>
<li><b>The model knows many bridge facts.</b> In E2 the passage about the actress is dropped by most heads, but the model knows that Viola is in Twelfth Night by William Shakespeare.</li>
<li><b>The answers are short names.</b> A name either survives or not; there is no long list to corrupt and no number to invent. This is unlike Qasper and MultiNews below.</li>
<li><b>What this does not show.</b> HotpotQA questions that are longer than 8,192 tokens, or a smaller budget, could behave differently. In the project's budget sweep (Supplement 1, Experiment B) HotpotQA lost points only at 4 MiB.</li>
</ul>
""")

EXAMPLES["hotpotqa"]["E1"] = dict(focus=["Lake Oval", "Albert Park is an inner suburb"],
    intro='<b>Question:</b> 1956 Night Series Cup games were played at what inner suburb of Melbourne that is 3km south of Melbourne\'s central business district? <b>Reference:</b> "Albert Park."<br><b>Evidence</b> (two hops, at 15% and 36%): "…with games being played at the Lake Oval, home ground of South Melbourne" and "Albert Park is an inner suburb of Melbourne…". <b>Key words:</b> "Lake Oval", "Albert Park is an inner suburb".',
    bullets=["All five answers are identical.",
             "The first hop (Lake Oval) is kept by few heads (5-14% for the evidence sentence), but the answer does not depend on that one sentence. The context has passages on five other Night Series years, and each says \"Games were played at the Lake Oval, Albert Park\". \"Albert Park\" occurs 39 times.",
             "HeadKV-R2 keeps the key words in the most heads (26%, 37 of them in the middle layers), PyramidKV in the fewest (13%). The difference does not matter here."])
EXAMPLES["hotpotqa"]["E2"] = dict(focus=["William Shakespeare"],
    intro='<b>Question:</b> What is the first name of the author who wrote the play in which Rønnaug Alten made her stage debut at Den Nationale Scene in 1930 as "Viola"? <b>Reference:</b> "William."<br><b>Evidence</b> (two hops, at 41% and 53%): the Rønnaug Alten passage, and "Viola is the protagonist of the play Twelfth Night, written by William Shakespeare." <b>Key words:</b> "William Shakespeare".',
    bullets=["All five answers are \"William\".",
             "SnapKV and PyramidKV keep no token of the Rønnaug Alten sentence in any head; Ada-SnapKV keeps it in one head. The first hop is gone, and the answer is still right.",
             "The second hop is easy to keep and easy to know: \"Viola\" occurs 43 times and \"Twelfth Night\" 21 times, and \"William Shakespeare\" is kept by 25-30% of heads. The model also knows from pretraining who wrote Twelfth Night.",
             "So this question tests the model's knowledge more than the cache."])
EXAMPLES["hotpotqa"]["E3"] = dict(focus=["named after William Wallace"],
    intro='<b>Question:</b> What lake in Australia is named after a Scottish Knight? <b>Reference:</b> "Lake Wallace."<br><b>Evidence</b> (one hop, at 71%): "Lake Wallace is a freshwater lake located in Edenhope in the Wimmera region of Victoria, Australia. The lake is named after William Wallace." <b>Key words:</b> "named after William Wallace".',
    bullets=["All five answers are \"Lake Wallace\".",
             "This is the one example where the evidence is not repeated (\"Lake Wallace\" occurs twice, in the same passage). All four methods keep the evidence sentence in 35-42% of heads, one of the highest values in this document.",
             "The question words (lake, Australia, named after, Scottish knight) match the sentence closely, so the last prompt tokens give it high scores (median rank 254). All four allocations keep it."])

# --------------------------------------------------------------------------- MultiNews
BENCH["multi_news"] = dict(num=5, short="MultiNews", title="MultiNews (summary of several news articles)", concl_num=10, intro="""
<p>Each MultiNews input has several news articles about one event. The model writes a summary of up to 512 tokens, and the official score is ROUGE-L against a human summary. There is no question, so the methods select tokens only with the attention of the last prompt tokens, which are the instruction "Now, write a one-page summary of all the news. Summary:"</p>
<p>I screened all 50 inputs. A summary is long, so the tables show only its first lines; the bullets quote the parts that decide the label. Full summaries are in <code>scored_candidates.json</code>.</p>
""", conclusion="""
<ul>
<li><b>Failures are invention, not silence.</b> In every MultiNews failure the summary is fluent and confident. When a fact is lost, the model writes a likely replacement: a different date (M1), a different violation (M3), a different way the man died (H3), different NASA news (H1).</li>
<li><b>Losing a fact does not always make a summary wrong.</b> In M1 no method keeps "2006" in any head except HeadKV-R2 (2 heads). Three methods simply do not mention the year and are correct; Ada-SnapKV writes "2002" and is wrong. In M3 the number 33 is lost by all four; PyramidKV writes "several homes" (correct), SnapKV writes "a home" (wrong). Whether a lost fact becomes an omission or an invention looks like chance.</li>
<li><b>Degenerate repetition is a MultiNews failure.</b> In H1 and H2 three methods repeat a heading or a paragraph until the 512-token limit. FullKV never repeats in the selected examples. HeadKV-R2 repeats too (H2), so this is not only a question of how many heads keep the evidence. But the evidence still matters: with it put back, none of the three H2 summaries loops, and 13 of the 15 random runs do.</li>
<li><b>HeadKV-R2 keeps the key facts in the most heads in all nine examples</b>, as on MultiFieldQA. It is correct in 7 of 9, the best of the four. It fails H2 by repetition although it keeps "has been fired" in 62% of heads, the highest value in that example.</li>
<li><b>Ada-SnapKV fails the most (6 of 9).</b> It fails all three medium examples. In M1 and M2 it keeps the key words in about as many heads as the methods that are correct, so retention alone does not explain its failures.</li>
<li><b>The swap test splits the MultiNews failures into three kinds.</b> Putting the evidence back fixes 11 of the 14 failing (method, example) pairs. In H2, H3 and SnapKV M3 it fixes the answer and random swaps mostly do not, so the lost evidence is the cause. In the medium Ada-SnapKV failures (M1, M2, M3), random swaps fix 2, 2 and 4 of 5 runs, so these failures are unstable. In H1 nothing fixes the summary.</li>
<li><b>ROUGE-L does not see these errors.</b> In H3 PyramidKV invents the accident and scores 26, more than every correct summary of E1 (19-25) and M2 (20-23). The compressed summaries in this section score between 13 and 36 whether they are right or wrong.</li>
<li><b>Averages hide the errors.</b> On all 50 MultiNews inputs, ROUGE-L falls from 27.9 (FullKV) to 20.7-21.5 (SnapKV, PyramidKV, Ada-SnapKV) and 24.2 (HeadKV-R2). A drop of 4-7 points sounds moderate. The examples show what is behind it: invented dates, events and causes of death in fluent text.</li>
</ul>
""")

EXAMPLES["multi_news"]["E1"] = dict(focus=["seized control of the country"],
    intro='<b>Topic:</b> military coup in Mali. <b>Checkpoints from the reference:</b> soldiers stormed the presidential palace and seized power; President Amadou Toumani Toure ousted; reason: the government\'s failure against the Tuareg rebellion; one month before Toure was due to leave office.<br><b>Evidence</b> (two copies, at 2% and 57%): "…announced Thursday that they had seized control of the country, ousting Mali\'s president…". <b>Key words:</b> "seized control of the country".',
    bullets=["All four summaries state all checkpoints. PyramidKV gives the reason only as \"the country's crisis\", which is less exact but not wrong.",
             "The main facts are in the first sentence of the first article and are repeated in the others. Even PyramidKV, which keeps the key words in the fewest heads (7%), has enough.",
             "All four add side details that are not in the sources (SnapKV: \"the third time in a decade\"; PyramidKV: the president \"was taken into custody and later released\"). The rule does not check these, but they show that invention starts even in easy summaries."])
EXAMPLES["multi_news"]["E2"] = dict(focus=["Spectacles.com"],
    intro='<b>Topic:</b> Snap sells its Spectacles glasses online. <b>Checkpoints:</b> now sold online; before only through vending machines or a pop-up store; price $129; resale prices up to $5,000.<br><b>Evidence</b> (two copies, at 7% and 23%): "…are now available on Spectacles.com. Before, the glasses were sold through vending machines…". <b>Key words:</b> "Spectacles.com".',
    bullets=["All four state the main event and contradict no checkpoint. Prices differ ($129.99, $130, none), and the sources contain both $129.99 and $130.",
             "The key words are kept by only 3-4% of heads in three methods, and by 16% in HeadKV-R2. The event is simple and the model can write it from the many other mentions of \"online\" and \"Spectacles\".",
             "PyramidKV adds an invented retail partnership with \"Best Buy and Walmart\", and Ada-SnapKV an invented smartwatch. These are side details, not checkpoints."])
EXAMPLES["multi_news"]["E3"] = dict(focus=["Lacey Act"],
    intro='<b>Topic:</b> federal raid on Gibson Guitar. <b>Checkpoints:</b> agents raided Gibson in Tennessee; allegation of illegally imported wood (Madagascar ebony); the Lacey Act; Gibson says the wood was legal.<br><b>Evidence</b> (at 32% and 45%): "They were enforcing the Lacey Act, a century-old endangered species law…". <b>Key words:</b> "Lacey Act".',
    bullets=["All four summaries are correct.",
             "SnapKV keeps \"Lacey Act\" in no head at all. Its summary does not name the law (\"wood from Madagascar, which is protected by laws in the United States\"). That omits a checkpoint but contradicts nothing, so it is correct by the rule. It also adds a paragraph claiming that the Internet Archive will donate its Wayback Machine to the Library of Congress. The sources contain only a boilerplate note about the Internet Archive; the donation is invented.",
             "The other three name the Lacey Act while keeping it in 0-8% of heads. The name appears three times in the sources, and the 2011 Gibson case is well known, so a fact that is almost absent from the cache can still appear in the answer."])
EXAMPLES["multi_news"]["M1"] = dict(focus=["2006"],
    intro='<b>Topic:</b> North and South Korea at the Pyeongchang Olympics. <b>Checkpoints:</b> the two Koreas under one unified flag; the first such arrangement since 2006; a 550-member North Korean delegation; a joint women\'s ice hockey team.<br><b>Evidence:</b> "will march together at the Winter Olympics opening ceremony under a unified flag" (at 1%), and the 2006 date in two places (at 9% and 80%). <b>Key words:</b> "2006".',
    bullets=["<b>Ada-SnapKV fails.</b> It writes that the two countries will compete together \"for the first time since the 2002 Winter Olympics in Salt Lake City\". The sources say 2006 in Turin. It also calls the agreement a \"joint bid\" and says it is \"the first time that North Korea has sent a delegation to the Winter Olympics\".",
             "No method keeps \"2006\" in any head except HeadKV-R2 (2 heads). The date has a low score (median rank 1,133-2,289), because the last prompt tokens are a generic instruction.",
             "SnapKV, PyramidKV and HeadKV-R2 do not mention the year at all, so they contradict nothing. Ada-SnapKV fills the gap with a wrong year. The cache is equally empty in all four; the difference is what the model writes.",
             "All four keep the unified-flag sentence in 18-24% of heads (not shown in the table), so the main event survives everywhere."],
    swap="With the evidence put back, the wrong year is gone. The summary names the unified flag and the joint hockey team and says \"for the first time in over a decade\", which fits 2006. No random swap repeats \"2002\" either, and two of the five random runs are also correct; the other three say the teams \"compete under the Olympic flag\" or loop. The year error is unstable: small changes to the cache remove it.")
EXAMPLES["multi_news"]["M2"] = dict(focus=["hit-and-miss", "shortchanging"],
    intro='<b>Topic:</b> critics on Peter Jackson\'s film The Lovely Bones. <b>Checkpoints:</b> Jackson\'s film of the novel; critics praise the vision of the afterlife; but the human story suffers (a mixed verdict).<br><b>Evidence</b> (at 2% and 80%): "…making the final product more hit-and-miss than unblemished triumph" and "…he shies from the challenge, shortchanging a story…". <b>Key words:</b> "hit-and-miss", "shortchanging".',
    bullets=["<b>Ada-SnapKV fails.</b> It says the film \"has been released to critical acclaim\" and \"received positive reviews from critics\". This reverses the main point of the reference.",
             "The three correct summaries say \"mixed reviews\". The word \"mixed\" does not appear in the sources; the model infers it from the critics' sentences that it kept.",
             "Ada-SnapKV keeps the key words in 12% of heads, about as many as SnapKV (11%) and PyramidKV (13%), which are correct. The negative half (\"shortchanging\", at 80%) is kept by no head in any method. So all four see mostly the positive opening of the review, and only Ada-SnapKV turns that into \"acclaim\".",
             "Head counts do not explain this failure. The swap test below shows that the dropped sentences matter, but they are not the only cause."],
    swap="With the dropped review sentences put back, Ada-SnapKV writes that the film \"has received mixed reviews from critics\". Two of the five random swaps also give \"mixed reviews\", and three keep \"critical acclaim\". The lost sentences help, but the verdict also flips with unrelated changes to the cache.")
EXAMPLES["multi_news"]["M3"] = dict(focus=["lead paint protections", "33 properties", "33 different homes"],
    intro='<b>Topic:</b> EPA fine for the Fixer Upper company. <b>Checkpoints:</b> Magnolia Homes (Chip and Joanna Gaines) pays a $40,000 EPA fine; for renovations without adequate lead paint protections; 33 renovations.<br><b>Evidence</b> (at 3%, 20% and 69%): "…home renovations conducted without adequate lead paint protections…", "…noncompliance at renovations of 33 properties…", "…violated in 33 different homes…". <b>Key words:</b> "lead paint protections", "33".',
    bullets=["<b>SnapKV fails.</b> It says the violations \"occurred at a construction site in Waco, Texas, where the company was renovating a home\". One home contradicts the 33 renovations. It also adds asbestos, which is not in the sources.",
             "<b>Ada-SnapKV fails.</b> It says Magnolia \"failed to properly label and store hazardous materials on its production sets\". It never mentions lead paint, which is the reason for the fine.",
             "All four methods lose almost everything: the key words are kept by 1% of heads (SnapKV, Ada-SnapKV, PyramidKV) or 3% (HeadKV-R2). The $40,000 fine survives in all four, because it is repeated in four places.",
             "PyramidKV (\"several homes\", \"lead-based paint\") and HeadKV-R2 (\"lead-based paint\") stay vague or correct with the same empty cache. As in M1, the lost fact becomes an omission in two methods and an invention in two."],
    swap="The two methods react differently. SnapKV with the evidence back writes \"without adequate lead paint protections\" and \"noncompliance at 33 different homes\". None of its random runs mentions lead paint; they invent hazardous waste, undisclosed chemicals or a Clean Water Act case, with fines from $10,000 to $100,000. For SnapKV the lost evidence is the cause. Ada-SnapKV is also correct after the swap, but four of its five random runs name lead-based paint as well, so its failure is unstable rather than caused by this evidence.")
EXAMPLES["multi_news"]["H1"] = dict(focus=["sequester"],
    intro='<b>Topic:</b> Congress and the budget sequester. <b>Checkpoints:</b> the sequester (automatic spending cuts); Congress is not worried and House Republicans pursue "deliberate idleness"; the House only renamed a NASA research center.<br><b>Evidence</b> (at 13% and 17%): "They have learned to stop worrying and love the sequester." <b>Distractor</b> (at 3%): the bill to "redesignate the Dryden Flight Research Center as the Neil A. Armstrong Flight Research Center". <b>Key words:</b> "sequester".',
    bullets=["<b>SnapKV, PyramidKV and Ada-SnapKV fail.</b> None of them mentions the sequester. They summarize the NASA renaming from the first article and then add NASA news that is not in the sources: a \"Planetary Defense Mission\", a Mars rover, a NASA budget increase.",
             "PyramidKV repeats three headings; Ada-SnapKV repeats the heading \"NASA's Dryden Flight Research Center\" and one paragraph 8 times, up to the 512-token limit.",
             "<b>HeadKV-R2 is correct.</b> It keeps \"sequester\" in 13% of heads (23 of them in the middle layers). The other three keep it in 3-4%. Its summary starts with the sequester and then mentions the renaming.",
             "The article is ironic: the main topic (the sequester) is told through a side story (the NASA bill). The side story comes first and the methods with few slots near the evidence keep only it. HeadKV-R2 also adds one invented paragraph on wealth inequality, which is not a checkpoint."],
    swap="The swap does not fix H1 in any method. With the sequester sentences put back, SnapKV and Ada-SnapKV still write only NASA news and repeat it. PyramidKV now mentions the sequester, but it invents a budget deal and repeats three headings. None of the 15 random runs is correct either. HeadKV-R2 keeps \"sequester\" in more heads, but giving the other caches these two sentences is not enough. What else HeadKV-R2 keeps that matters, this test does not show.")
EXAMPLES["multi_news"]["H2"] = dict(focus=["has been fired"],
    intro='<b>Topic:</b> a school resource officer fired after a classroom video. <b>Checkpoints:</b> deputy Ben Fields has been fired; after videos of him throwing a black female student across a classroom; the sheriff called the force unacceptable; a Justice Department investigation.<br><b>Evidence</b> (at 1% and 55%): "The South Carolina Sheriff\'s deputy captured on video forcefully removing a student from class has been fired…". <b>Key words:</b> "has been fired".',
    bullets=["<b>SnapKV fails twice.</b> It says the deputy \"has been placed on administrative leave pending the outcome of the investigations\", which contradicts the firing in its own first sentence, and it repeats three paragraphs up to three times.",
             "<b>Ada-SnapKV fails</b> by repeating one paragraph twice. <b>HeadKV-R2 fails</b> by repeating its whole summary after \"In related news, a South Carolina sheriff's deputy has been fired…\".",
             "<b>PyramidKV is the only correct summary</b>, and it keeps the key words in the fewest heads (14%, against 16-24%). HeadKV-R2 keeps them in the most (24%) and fails.",
             "The facts are kept here: all four state the firing. The failure is in generation: three of the four summaries hit the 512-token limit and loop. FullKV ends normally. This is a different failure type from H1 and H3. The swap test below shows that the loops still depend on the evidence."],
    swap="The swap fixes all three. With the \"has been fired\" sentences put back, SnapKV, Ada-SnapKV and HeadKV-R2 each write a summary that ends on its own (367-423 tokens), states the firing and repeats nothing. Of the 15 random runs, 13 still loop, one says the deputy was \"placed on administrative leave\", and one (HeadKV-R2) does not loop but calls the student \"him\". So the loops come from missing evidence, even though the failing summaries already stated the firing.")
EXAMPLES["multi_news"]["H3"] = dict(focus=["laid down", "path of her BMW", "died about 45 minutes later"],
    intro='<b>Topic:</b> a man killed at his birthday party. <b>Checkpoints:</b> Jonathan Merkley run over by a friend on his 34th birthday; he lay down in front of her moving BMW; she did not stop; a hotel near San Diego; he died about 45 minutes later in hospital.<br><b>Evidence</b> (at 4%, 18% and 66%): "A 34-year-old man laid down in front of a car driven by a friend…", "…walked into the path of her BMW…", "…died about 45 minutes later at a hospital". <b>Key words:</b> "laid down", "path of her BMW", "died about 45 minutes later".',
    bullets=["<b>All four fail, in different ways.</b>",
             "SnapKV: he was hit \"attempting to cross the street\" after a party at \"a private residence\", by a driver who \"fled the scene\". The cause of death is invented.",
             "PyramidKV: he was \"struck and killed by a vehicle while walking away from a party at a friend's house\", and the driver \"remained at the scene\".",
             "Ada-SnapKV keeps the mechanism (\"he laid down on the road, and a BMW driven by a 25-year-old woman struck and killed him\") but says the driver \"remained at the scene and cooperated with police\", the opposite of the sources.",
             "HeadKV-R2 keeps the mechanism and the friend, but says he \"was pronounced dead at the scene\" and puts the hotel \"in Garden Grove\" (his home town, which the article names next to the hotel).",
             "The two methods that keep the key words in the most heads (Ada-SnapKV 15%, HeadKV-R2 18%) get the mechanism right; the two with fewer (SnapKV 11%, PyramidKV 8%) invent a street accident. But even the best-kept summaries get a second fact wrong. The story has several surprising facts (he lay down, she drove on, he died later), and at 16 MiB no method keeps all of them."],
    swap="The swap fixes all four. In every evidence run he lies down in front of the friend's car, no one says she stopped, and he dies about 45 minutes later in hospital. No random run states the 45 minutes. The random swaps still fix 9 of 20 runs: none for Ada-SnapKV, 2 for SnapKV, 3 for HeadKV-R2 and 4 for PyramidKV. So the late death comes back only with the evidence, while the other errors change from run to run.")

# --------------------------------------------------------------------------- placeholders, filled after the Qasper and LCC runs
BENCH["qasper"] = dict(num=4, short="Qasper", title="Qasper (questions on NLP research papers)", concl_num=10, intro="""
<p>Each Qasper input is one NLP research paper and one question about it. The official score is token F1. Answers are short: a name, a number, or a list of names. I screened the first 100 inputs of the frozen order, in two runs of 50 with the same settings (<code>expF_qasper_20261202</code>, <code>expF_qasper2_20261203</code>). The first 50 gave only one clear medium example, so I ran 50 more.</p>
<p>Two candidates were replaced before the analysis. In one (order 63), SnapKV and Ada-SnapKV call the ensemble "a greedy algorithm". The paper averages the predictions, but it also calls its model selection a "greedy ensemble", so the label is not clear. In the other (order 46, answer "BERT"), no sentence in the paper states the answer, so I could not measure evidence retention.</p>
""", conclusion="""
<ul>
<li><b>Qasper fails by substitution.</b> In every failure the answer has the right form (a list of datasets, a number, a model name) and one item is replaced by a likely item: "Fisher's Iris" for Fisher Phase 1 (H1), 100 for 1000 (M2), a "ghost layer" for ghost clusters (M3), WebQuestions or TriviaQA for WebQSP (H3). Only one of these replacements (WebQuestions) occurs in the paper.</li>
<li><b>HeadKV-R2 keeps the key words in the most heads in all nine examples</b>, as on MultiFieldQA and MultiNews. It is correct in 8 of 9. SnapKV, PyramidKV and Ada-SnapKV are correct in 4, 3 and 5 of 9.</li>
<li><b>The lost evidence causes almost every Qasper failure.</b> Putting the evidence back fixes all 16 failing (method, example) pairs. The 80 random swaps fix only 5 runs, in three pairs (PyramidKV M1 and M2, Ada-SnapKV H1). Qasper is the benchmark where the swap test gives the clearest result.</li>
<li><b>The head count is a weak measure of retention.</b> It matches the label in H1 (HeadKV-R2 keeps "Fisher Phase 1 corpus" in 40 heads, the others in 8-13). It does not in H2, where all four keep the evidence in 67-75 heads and the swap still fixes the three failures, or in M3, where SnapKV is correct with 15 heads and Ada-SnapKV fails with 22. A head is counted if it keeps one token of the key words. The swap put back 2,685-7,410 missing (head, evidence token) slots per case, and that is what fixes the answers.</li>
<li><b>Qasper is harder than HotpotQA for the compressed methods.</b> The answer is usually stated once or twice in a paper of 3,000-7,000 tokens, not repeated across many passages, and the model cannot know it from pretraining. On all 50 inputs of the first run, F1 falls from 42.4 (FullKV) to 33.8 (SnapKV, Ada-SnapKV) and 37.3 (PyramidKV); HeadKV-R2 scores 43.7.</li>
</ul>
""")

EXAMPLES["qasper"]["E1"] = dict(
    intro='<b>Question:</b> What cyberbulling topics did they address? <b>Reference:</b> "personal attack, racism, and sexism".<br><b>Evidence</b> (at 15%): "…for three topics of cyberbullying (personal attack, racism, and sexism)…". <b>Key words:</b> "personal attack, racism, and sexism".',
    bullets=["All five answers list the three topics.",
             "The topics are named five times in the paper, and the dataset section names them again. All four methods keep the key words in 21-27% of heads.",
             "F1 varies from 67 to 83 only because of extra words such as \"Three cyberbullying topics were addressed\"."])
EXAMPLES["qasper"]["E2"] = dict(
    intro='<b>Question:</b> What sentiment analysis dataset is used? <b>Reference:</b> "IMDb dataset of movie reviews".<br><b>Evidence</b> (at 12%): "The corpus used for sentiment analysis is the IMDb dataset of movie reviews". <b>Key words:</b> "IMDb dataset of movie reviews".',
    bullets=["All five name the IMDb dataset. The compressed methods drop \"of movie reviews\", which costs F1 (67 against 100) but not correctness.",
             "\"IMDb\" occurs four times, and the question words (sentiment analysis, dataset) match the evidence sentence. All four keep it in 27-33% of heads."])
EXAMPLES["qasper"]["E3"] = dict(
    intro='<b>Question:</b> How was the training data translated? <b>Reference:</b> "using the machine translation platform Apertium".<br><b>Evidence</b> (at 25% and 34%): "…using the machine translation platform Apertium BIBREF5" and "Again, the machine translation platform Apertium BIBREF5 was used…". <b>Key words:</b> "Apertium" (both places).',
    bullets=["All five name Apertium. Ada-SnapKV repeats the phrase (\"which was accessed through the machine translation platform Apertium\"); that lowers F1 to 45 but adds no false fact.",
             "The name occurs twice, and all four keep it in 20-28% of heads."])
EXAMPLES["qasper"]["M1"] = dict(
    intro='<b>Question:</b> what NMT models did they compare with? <b>Reference:</b> "RNN-based NMT model, Transformer-NMT".<br><b>Evidence</b> (at 52% and 78%): "We take this model as the basic RNN-based NMT model in the following experiments" and "Transformer-NMT. We also trained the Transformer model…". <b>Key words:</b> "basic RNN-based NMT model", "Transformer-NMT".',
    bullets=["<b>PyramidKV fails.</b> It writes \"RNN-based NMT, RNN-based NMT, and RNN-based NMT\": one model three times, and no Transformer.",
             "<b>SnapKV fails.</b> It lists three models, two of them the same RNN model (\"RNN-based RNN-based NMT model, RNN-based NMT model, and Transformer-based NMT model\"). The Transformer is there, but the list of compared models is wrong.",
             "The \"basic RNN-based NMT model\" sentence is kept by no head in SnapKV and PyramidKV, by 1 in Ada-SnapKV and by 11 in HeadKV-R2. The phrase \"RNN-based NMT\" occurs 15 times in the paper, so the RNN model is easy to name anyway.",
             "\"Transformer-NMT\" is kept by 30-39 heads in SnapKV, PyramidKV and Ada-SnapKV, and by 54 in HeadKV-R2. PyramidKV keeps it in 30 heads and still drops it. The repeated phrase seems to push the answer into a loop before the second model is reached."],
    swap="Both methods write \"RNN-based NMT and Transformer-NMT\" after the swap. No random swap fixes SnapKV. Two of five random swaps fix PyramidKV, so its loop also breaks with unrelated changes.")
EXAMPLES["qasper"]["M2"] = dict(
    intro='<b>Question:</b> What is their definition of tweets going viral? <b>Reference:</b> "retweeted more than 1000 times".<br><b>Evidence</b> (at 48%): "…we consider that a tweet went viral if it was retweeted more than 1000 times." (the number occurs again at 54%). <b>Key words:</b> "more than 1000 times".',
    bullets=["<b>SnapKV and PyramidKV fail.</b> Both write \"more than 100 times\". The number 100 with this phrase does not occur in the paper.",
             "Ada-SnapKV and HeadKV-R2 keep the evidence in more heads (47 and 65) than SnapKV (44) and PyramidKV (37). The difference is small for SnapKV, so the number of heads alone does not decide this example.",
             "A digit dropped from a number is a typical substitution: the answer has the right form and a wrong value."],
    swap="Both write \"more than 1000 times\" after the swap. Random swaps fix none of the SnapKV runs and one of the PyramidKV runs. The wrong number comes from the lost evidence.")
EXAMPLES["qasper"]["M3"] = dict(
    intro='<b>Question:</b> What is the GhostVLAD approach? <b>Reference:</b> "extension of the NetVLAD, adds Ghost clusters along with the NetVLAD clusters".<br><b>Evidence</b> (at 42%): "…it adds Ghost clusters along with the NetVLAD clusters." <b>Key words:</b> "Ghost clusters".',
    bullets=["<b>PyramidKV and Ada-SnapKV fail.</b> Both say GhostVLAD \"adds a ghost layer\". The paper adds clusters, not a layer; \"ghost layer\" does not occur in it.",
             "SnapKV (\"adds a ghost cluster\") and HeadKV-R2 (\"adding ghost clusters\") are correct.",
             "The failing methods keep \"Ghost clusters\" in 11 (PyramidKV) and 22 (Ada-SnapKV) heads. HeadKV-R2 keeps it in 41. SnapKV keeps it in only 15 and is correct, so the margin is thin."],
    swap="Both write \"adds Ghost clusters\" after the swap, and no random swap fixes either; the random runs keep a \"ghost layer\" or invent an \"extra layer\" or a \"ghost term\". Ada-SnapKV keeps the key words in 22 heads and still needed the rest of the sentence.")
EXAMPLES["qasper"]["H1"] = dict(focus=["Fisher Phase 1 corpus"],
    intro='<b>Question:</b> What datasets did they use for evaluation? <b>Reference:</b> "CSAT dataset, 20 newsgroups, Fisher Phase 1 corpus".<br><b>Evidence</b> (at 49-50%, three lines of one list): "CSAT dataset for CSAT prediction", "20 newsgroups for topic identification task…", "Fisher Phase 1 corpus for topic identification task". <b>Key words:</b> the three names; the table shows "Fisher Phase 1 corpus".',
    bullets=["<b>SnapKV and Ada-SnapKV fail.</b> Both replace the third dataset with \"Fisher's Iris\". The Iris dataset does not occur in the paper; the model completes \"Fisher\" with a famous dataset name.",
             "<b>PyramidKV fails.</b> It lists \"20 newsgroups\" twice and drops Fisher.",
             "<b>HeadKV-R2 is correct.</b> It keeps \"Fisher Phase 1 corpus\" in 40 heads (25 of them in the middle layers). The other three keep it in 8-13. The first two names are kept better (CSAT dataset: 38-65 heads), and all four get those right.",
             "This is the clearest case in this benchmark where the number of heads that keep the evidence matches the label."],
    swap="All three name \"Fisher Phase 1 corpus\" after the swap. No random swap fixes SnapKV or PyramidKV. Two random runs of Ada-SnapKV write \"and Fisher\" without \"Phase 1 corpus\"; I count them as correct because they name the paper's Fisher dataset, but they do not restore the full name. The lost evidence is the cause.")
EXAMPLES["qasper"]["H2"] = dict(
    intro='<b>Question:</b> How large is the Twitter dataset? <b>Reference:</b> "1,873 Twitter conversation threads, roughly 14k tweets".<br><b>Evidence</b> (at 46%): "We have downloaded 1,873 Twitter conversation threads, roughly 14k tweets…". <b>Key words:</b> "1,873 Twitter conversation threads", "roughly 14k tweets".',
    bullets=["<b>SnapKV, PyramidKV and Ada-SnapKV fail.</b> They give both true numbers and then add \"and approximately 14,000 users\". The paper gives no user count for this dataset.",
             "<b>HeadKV-R2 is correct.</b> It gives only the two true numbers.",
             "All four keep the evidence in almost the same number of heads (67-75 of 256). Nothing is missing; the failing methods add a fact. The head count does not explain this failure. The swap test below shows that the missing evidence tokens do."],
    swap="Putting the evidence back removes the invented user count in all three: each answer becomes \"1,873 conversation threads, roughly 14,000 tweets\". No random swap does this; the random runs keep \"approximately 14,000 users\" or turn the threads into \"approximately 14,000 conversation threads\". The failing methods kept the key words in 67-73 heads, close to HeadKV-R2's 75, but each still missed 3,155-3,236 (head, evidence token) slots. A head counts as keeping a phrase if it keeps one token of it, so the head count hides how much of the sentence is gone.")
EXAMPLES["qasper"]["H3"] = dict(
    intro='<b>Question:</b> On which benchmarks they achieve the state of the art? <b>Reference:</b> "SimpleQuestions, WebQSP".<br><b>Evidence</b> (at 68%): "We use the SimpleQuestions BIBREF2 and WebQSP BIBREF25 datasets." <b>Key words:</b> "WebQSP".',
    bullets=["<b>All four fail.</b> Each keeps SimpleQuestions and replaces WebQSP: SnapKV with \"TriviaQA\" (not in the paper), PyramidKV, Ada-SnapKV and HeadKV-R2 with \"WebQuestions\".",
             "WebQuestions occurs once in the paper, at 6%, as an example of a multi-relation task. WebQSP is built from WebQuestions, so the substitute is a close neighbour.",
             "HeadKV-R2 keeps \"WebQSP\" in 27 heads, the other three in 4-11. The evidence sentence occurs late (68%) in the longest input of this set (6,822 tokens), and no method keeps it in enough heads to win against the better-known name."],
    swap="All four, HeadKV-R2 included, write \"SimpleQuestions and WebQSP\" after the swap. No random swap does. The lost sentence is the cause, and HeadKV-R2's 27 heads were not enough.")
BENCH["lcc"] = dict(num=6, short="LCC", title="LCC (next line of code)", concl_num=10, intro="""
<p>Each LCC input is the start of a source file (Java, C# or Python), cut in the middle. The model writes the next lines, and the official score is the edit similarity of the first non-comment line. There is no question; the last prompt tokens are the code just before the gap. The inputs are short (1,261-3,766 tokens in this section), so each head keeps a larger share of the prompt than in the other benchmarks.</p>
<p>I screened the first 100 inputs of the frozen order, in two runs of 50 (<code>expF_lcc_20261202</code>, <code>expF_lcc2_20261203</code>). The first 50 gave only one hard example. Every 1-of-4 candidate in the 100 inputs was won by HeadKV-R2, so H2 and H3 cannot be won by different methods. The table shows the first line as scored; "Key code kept" counts the heads that keep at least one token of the key code.</p>
""", conclusion="""
<ul>
<li><b>Code completion is mostly copying.</b> In every example the correct line, or the pattern for it, is already in the file. The easy examples copy code from near the gap or from a repeated pattern (E1, E3), or a line that occurs once at 61% (E2).</li>
<li><b>Failures replace a far identifier with a likely one.</b> When the needed name occurs once and far from the gap, the methods write a plausible name instead: "TAUPE" or a near key ("Valeur") for TAUX (M1), "created_at" (H3), <code>get_command_obj</code> (M3), or the near, shorter call (<code>requestMana</code> in H2). This is the same substitution as in Qasper.</li>
<li><b>HeadKV-R2 keeps far code in more heads and near code in fewer heads.</b> For the far key code in M1, H1, H2 and H3 it keeps 4-23 heads, against 1-8 for the other three, and it wins H2. For code near the gap it keeps the fewest heads (E1: 95 against 151-165; E3: 111 against 194-211). It gives half of its heads 30 slots or fewer and a few heads several hundred. Near code is kept so widely that this costs nothing here.</li>
<li><b>One head can be enough.</b> In M1 SnapKV keeps "TAUX" in 1 head and writes it correctly. PyramidKV also keeps it in 1 head and fails.</li>
<li><b>Head counts do not explain M2 and M3.</b> PyramidKV keeps <code>ListenableFutureTask</code> in 103 heads, more than any other method, and writes an <code>AsyncTask</code>. Ada-SnapKV keeps <code>get_finalized_command</code> in 146 heads and writes a different method. The swap test separates the two: SnapKV in M2 still needed the dropped evidence tokens, while the M3 failure is unstable (random swaps fix 3 of 5 runs).</li>
<li><b>The swap test confirms the far-code failures.</b> Putting the evidence back fixes 11 of the 16 failing pairs. It fixes H2 in all three methods and H3 in three of four (the fourth has a syntax slip), and no random swap does. It fixes H1 for SnapKV and Ada-SnapKV but not for PyramidKV and HeadKV-R2. In M1 it fixes neither method: with TAUX put back, both copy VALEUR from the sibling function above the gap. All 12 random runs that fix an answer are in the medium examples.</li>
<li><b>The average hides the errors.</b> On all 100 inputs, the mean edit similarity is 58.3 for FullKV and 58.4-64.5 for the compressed methods, so compression looks harmless or even helpful. The share of first lines that are exactly right (whitespace ignored) tells a different story: FullKV 23, HeadKV-R2 24, SnapKV and Ada-SnapKV 17, PyramidKV 13 out of 100. Edit similarity gives most of the points to a near miss such as "TAUPE" for "TAUX" (95).</li>
</ul>
""")

EXAMPLES["lcc"]["E1"] = dict(col="Key code kept",
    intro='<b>File:</b> Java, writing a number as bytes. The gap is inside a loop that fills <code>arr[i] = (byte) (temp &amp; 0xFF);</code>. <b>Reference:</b> <code>temp &gt;&gt;= 8;</code><br><b>Evidence:</b> an earlier loop (at 57%) with <code>temp &gt;&gt;= MAXIMUM_NO_OF_DIGITS;</code> (a constant equal to 8), and the comment just above the gap (at 96%): "masking the last 8 bist". <b>Key code:</b> <code>temp &gt;&gt;=</code>, "last 8 bist".',
    bullets=["All five write the reference line.",
             "The comment is close to the gap, and all four methods keep it in many heads (88-143). The earlier loop is kept by 48-67 heads.",
             "HeadKV-R2 keeps the key code in the fewest heads (37%, against 59-64%). This is its budget table: half of its heads have 30 slots or fewer. It does not matter here."])
EXAMPLES["lcc"]["E2"] = dict(col="Key code kept",
    intro='<b>File:</b> C#, an event property <code>SelectedFolderChanged</code>; the gap is its first accessor. <b>Reference:</b> <code>add { _selectedFolderChanged += value; }</code><br><b>Evidence</b> (at 61%): the same accessor in an earlier copy of the class. <b>Key code:</b> <code>_selectedFolderChanged += value</code>.',
    bullets=["All five copy the line.",
             "The line occurs only once, at 61%, and 18-24% of heads keep it. That is enough because the pattern <code>add { _field += value; }</code> is common C# and the field name is declared at 28%."])
EXAMPLES["lcc"]["E3"] = dict(col="Key code kept",
    intro='<b>File:</b> C#, a network adapter base class; the gap is the body of <code>ServerGetTimeout()</code>. <b>Reference:</b> <code>throw new NotSupportedException();</code><br><b>Evidence</b> (at 78% and 95%): the bodies of the sibling methods <code>ClientGetTimeout()</code> and <code>ServerSetTimeout(int)</code>, which throw the same exception. <b>Key code:</b> <code>throw new NotSupportedException</code>.',
    bullets=["All five write the line. All five also drop the indentation, which the rule allows (edit similarity 85).",
             "The pattern occurs four times, the last one seven lines before the gap. SnapKV keeps it in 82% of heads, the highest value in this document; HeadKV-R2 in 43%."])
EXAMPLES["lcc"]["M1"] = dict(col="Key code kept",
    intro='<b>File:</b> Python, a converter for French XML keys (<code>if key == \'ASSIETTE\'</code>, <code>elif key == \'SEUIL\'</code>, …). <b>Reference:</b> <code>elif key == \'TAUX\':</code><br><b>Evidence</b> (at 16%): the only occurrence of the key, in a comment: <code># TAUX = \'rate\', …</code>. <b>Key code:</b> <code>TAUX</code>.',
    bullets=["<b>PyramidKV fails</b> with <code>elif key == \'Valeur\':</code> and <b>Ada-SnapKV fails</b> with <code>elif key == \'TAUPE\':</code>. \"TAUPE\" does not occur in the file. \"Valeur\" is a changed spelling of the key VALEUR, which the sibling function just above the gap handles.",
             "Almost nothing of the evidence survives: SnapKV and PyramidKV keep \"TAUX\" in 1 head, Ada-SnapKV in 2, HeadKV-R2 in 4. SnapKV and HeadKV-R2 still write TAUX. One kept head can be enough, and one kept head can also not be enough (PyramidKV).",
             "Edit similarity gives \"TAUPE\" 95 points, almost the full score for a key that does not exist."],
    swap="The swap does not fix M1, but random swaps do. With \"TAUX = 'rate'\" put back, both methods write <code>elif key == 'VALEUR':</code>. The sibling function just above the gap has the same branches (code, SEUIL, tail and text), followed by VALEUR, so this is a copy of near code. The random swaps give TAUX in 5 of 5 runs for Ada-SnapKV and 2 of 5 for PyramidKV. At this budget the choice between the far comment and the near sibling is unstable.")
EXAMPLES["lcc"]["M2"] = dict(col="Key code kept",
    intro='<b>File:</b> Java (Android), a class that loads a bitmap in the background. <b>Reference:</b> <code>task = new ListenableFutureTask&lt;&gt;(callable);</code><br><b>Evidence</b> (at 90% and 94%): the field declaration <code>private ListenableFutureTask&lt;Bitmap&gt; task;</code> and <code>return new ListenableFutureTask&lt;&gt;(…)</code>. <b>Key code:</b> <code>ListenableFutureTask</code>.',
    bullets=["<b>SnapKV and PyramidKV fail.</b> Both write <code>task = new AsyncTask&lt;Callable&lt;Bitmap&gt;, Void, Bitmap&gt;(…) {</code>. AsyncTask occurs in the file only as an import at 5%. The type does not match the field.",
             "The evidence is not lost. PyramidKV keeps it in 103 heads, the most of the four, and SnapKV in 72, as many as HeadKV-R2. The head count does not show a retention failure. The swap test below shows that SnapKV still needed the evidence tokens it dropped.",
             "\"Background task in Android\" is a strong prior for AsyncTask. With part of the file missing, the prior wins in two methods."],
    swap="Both write the reference line after the swap. For SnapKV no random swap does, so the evidence tokens it had dropped are the cause, although it kept the type name in 72 heads. For PyramidKV two of five random swaps also give <code>ListenableFutureTask</code>.")
EXAMPLES["lcc"]["M3"] = dict(col="Key code kept",
    intro='<b>File:</b> Python distutils, a method that collects the inputs of an install command. <b>Reference:</b> <code>build_ext = self.get_finalized_command(\'build_ext\')</code><br><b>Evidence</b> (at 98%): two lines above the gap, <code>build_py = self.get_finalized_command(\'build_py\')</code>. <b>Key code:</b> <code>get_finalized_command</code>.',
    bullets=["<b>Ada-SnapKV fails</b> with <code>self.get_command_obj(\'build_ext\')</code>. This is a real distutils method, but it does not finalize the command, so the code does something different. It does not occur in the file.",
             "Ada-SnapKV keeps the evidence in 146 heads (57%). The line it should copy is two lines above the gap, and it still changes the method name. Retention does not explain this failure."],
    swap="The swap gives <code>get_finalized_command</code>, but three of five random swaps do too. The failure is unstable, not caused by lost evidence. This agrees with the 146 heads that keep the line.")
EXAMPLES["lcc"]["H1"] = dict(col="Key code kept", focus=["int sizeAfter"],
    intro='<b>File:</b> Java, a test class with many similar tests. Each test stores <code>int sizeBefore = getNamespaceResolverSize(desc);</code>, writes the object, then stores <code>int sizeAfter = …</code> and compares the two. The current test stored sizeBefore at 97%; the gap follows <code>streamWriter.flush();</code>. <b>Reference:</b> <code>int sizeAfter = getNamespaceResolverSize(desc);</code><br><b>Evidence:</b> the sizeAfter lines of two earlier tests (at 63% and 69%) and the sizeBefore line of this test. <b>Key code:</b> <code>int sizeAfter</code> (shown in the table).',
    bullets=["<b>All four fail</b> with the same line, <code>writer.close();</code>. In two other tests (at 71% and 78%), <code>writer.close();</code> follows the writing step.",
             "<code>int sizeAfter</code> is kept by 1-2 heads in SnapKV, PyramidKV and Ada-SnapKV, and by 7 in HeadKV-R2. The sizeBefore line of this test is kept better (12-61 heads), but the model needs the second half of the pattern.",
             "This is the longest LCC input here (3,766 tokens). The sizeAfter pattern occurs four times, so more copies did not help. The closest copy of \"what comes after writing\" in the kept tokens was <code>writer.close();</code>."],
    swap="The swap fixes SnapKV and Ada-SnapKV: both write the sizeAfter line, and no random swap does. It does not fix PyramidKV (<code>streamWriter.close();</code>) or HeadKV-R2 (<code>writer.close();</code>). HeadKV-R2 keeps the key code in the most heads, and the restored evidence does not change its answer at all.")
EXAMPLES["lcc"]["H2"] = dict(col="Key code kept", focus=["requestManaExact"],
    intro='<b>File:</b> Java, a mana helper class. The gap ends <code>requestManaExactForTool(…)</code>, which must call the exact version with the four arguments. <b>Reference:</b> <code>return requestManaExact(stack, player, cost, remove);</code><br><b>Evidence:</b> the definition <code>public static boolean requestManaExact(ItemStack stack, EntityPlayer player, int manaToGet, boolean remove)</code> (at 30%) and the non-exact tool version, which calls <code>requestMana(stack, player, cost, remove)</code> (at 92%). <b>Key code:</b> <code>requestManaExact</code> (shown in the table).',
    bullets=["<b>SnapKV fails</b> with <code>return requestMana(cost, remove);</code> and <b>Ada-SnapKV</b> with <code>return requestMana(player, cost, remove);</code>: the wrong method and missing arguments. <b>PyramidKV</b> writes a different expression with a multiplier.",
             "<b>HeadKV-R2 is correct.</b> It keeps <code>requestManaExact</code> (at 30%) in 21 heads. The other three keep it in 1-5. All four keep the near call to <code>requestMana</code> in 97-137 heads, and the failing methods copy that near call.",
             "This is the LCC example where retention of far code best matches the label."],
    swap="All three write the reference line after the swap, and no random swap does. This is the clearest LCC case: the lost far definition is the cause.")
EXAMPLES["lcc"]["H3"] = dict(col="Key code kept",
    intro='<b>File:</b> Django migration. The gap is in the field list of the model <code>State</code> (code, name, latitude, longitude, map area). <b>Reference:</b> <code>(\'created\', models.DateTimeField(auto_now_add=True, null=True)),</code><br><b>Evidence:</b> the other geographic models City (at 10%), District (at 25%) and Location (at 53%) use exactly this field. Thirteen other models use it without <code>null=True</code>. <b>Key code:</b> <code>null=True</code> in those three fields.',
    bullets=["<b>SnapKV, PyramidKV and Ada-SnapKV fail</b> with <code>(\'created_at\', models.DateTimeField(auto_now_add=True)),</code>. The name <code>created_at</code> occurs nowhere in the file; it is the most common Django name for this field.",
             "<b>HeadKV-R2 fails</b> more narrowly: <code>(\'created\', models.DateTimeField(auto_now_add=True)),</code>. It copies the field name from the file, but takes the version of the 13 other models that use <code>auto_now_add=True</code>.",
             "HeadKV-R2 keeps the evidence in 23 heads, the others in 4-8. That is enough to copy the file's field name, not enough to pick the right one of two variants."],
    swap="Ada-SnapKV, PyramidKV and HeadKV-R2 write the reference after the swap, with <code>null=True</code>. No random run adds <code>null=True</code>. SnapKV also writes the right field and <code>null=True</code>, but drops the opening parenthesis, which is a syntax error, so I count it as incorrect.")

FINAL = """
<h2>7. Conclusions across all five benchmarks</h2>
<p>This section puts the four benchmarks above next to MultiFieldQA from the main report. The counts are for selected examples. Medium and hard examples were chosen because some methods fail them, so the counts are not accuracy estimates.</p>
<h3>7.1 Results by benchmark</h3>
<table>
<tr><th>Benchmark (correct of 9)</th><th class="n">SnapKV</th><th class="n">PyramidKV</th><th class="n">Ada-SnapKV</th><th class="n">HeadKV-R2</th><th>Typical failure</th></tr>
<tr><td>MultiFieldQA (main report)</td><td class="n">5</td><td class="n">5</td><td class="n">5</td><td class="n">7</td><td>a list item or title replaced; wrong entry bound to a name</td></tr>
<tr><td>HotpotQA*</td><td class="n">3 of 3</td><td class="n">3 of 3</td><td class="n">3 of 3</td><td class="n">3 of 3</td><td>none at 16 MiB (29 of 29 inputs)</td></tr>
<tr><td>Qasper</td><td class="n">4</td><td class="n">3</td><td class="n">5</td><td class="n">8</td><td>one item replaced by a likely item</td></tr>
<tr><td>MultiNews</td><td class="n">5</td><td class="n">7</td><td class="n">3</td><td class="n">7</td><td>invented fact; repeated paragraphs</td></tr>
<tr><td>LCC</td><td class="n">5</td><td class="n">4</td><td class="n">4</td><td class="n">7</td><td>far identifier replaced by a common one</td></tr>
<tr><td><b>Medium and hard only (24 examples)</b></td><td class="n"><b>7</b></td><td class="n"><b>7</b></td><td class="n"><b>5</b></td><td class="n"><b>17</b></td><td></td></tr>
</table>
<p class="small">* HotpotQA has no medium or hard example, so it has three easy examples only. In the whole screen, all four methods are correct on all 19 questions that FullKV answers correctly.</p>
<h3>7.2 Why the four caches behave differently</h3>
<ul>
<li><b>All four score tokens the same way.</b> Each method keeps the prompt tokens that the last 8 prompt tokens attend to most. They differ only in how many slots each layer and head gets: SnapKV 128 per head everywhere; PyramidKV many in early layers and few in late layers (213 down to 27); Ada-SnapKV the same total per layer, moved to the heads with the highest scores; HeadKV-R2 a fixed table per head (2 to 728), measured once on retrieval and reasoning tasks.</li>
<li><b>So the methods differ most when the evidence has a low score.</b> The score is high when the last prompt tokens point at the evidence: a question that repeats the evidence words (HotpotQA E3, Qasper E2), or code just above the gap (LCC E1, E3, M3). Then all four keep it. The score is low when the last tokens are a generic instruction (MultiNews) or code that does not name the far identifier (LCC M1, H1-H3), or when the evidence is one line in a long paper (Qasper H1, H3). Then the allocation decides.</li>
<li><b>HeadKV-R2 wins most of these low-score cases.</b> It keeps far evidence that the other methods drop, mostly in middle-layer heads (Qasper H1: 25 of its 40 heads are in layers 10-21): Qasper H1 (40 heads against 8-13), LCC H2 (21 against 1-5), MultiNews H1 (33 against 7-11). The swap test confirms the first two: put back the evidence in the other caches and they answer correctly. It does not confirm MultiNews H1. In 17 of the 24 medium and hard examples it is correct, against 5-7 for the others. Every 1-of-4 candidate that I found in Qasper and LCC was won by HeadKV-R2.</li>
<li><b>Its cost is near context.</b> Half of its heads have 30 slots or fewer. On LCC it keeps code close to the gap in the fewest heads (E1, E3). That costs nothing here, because near code is kept so widely, but it is the trade it makes. On MultiFieldQA H3 it kept a second, similar entry and bound the name to the wrong one; SnapKV won that example.</li>
<li><b>PyramidKV is weakest when late layers matter.</b> It gives late layers 27 to 81 slots per head. It is the only method with no correct medium or hard Qasper answer. On MultiNews it is correct in 7 of 9; I did not find why the difference is so large.</li>
<li><b>Ada-SnapKV moves slots to the heads that already score high.</b> That cannot help evidence that has a low score in every head. It fails all six medium and hard MultiNews examples, and it fails M1 and M2 there while keeping the key words in about as many heads as the methods that are correct.</li>
</ul>
<h3>7.3 Why the benchmarks behave differently</h3>
<ul>
<li><b>Repetition protects.</b> HotpotQA contexts repeat the answer many times ("Albert Park" 39 times), and the model knows many bridge facts. No method fails. MultiNews repeats the main event across articles, so the main event survives and the details fail.</li>
<li><b>A single statement is fragile.</b> Qasper and MultiFieldQA state the answer once or twice in one document. LCC names a far identifier once. These are where the methods differ most.</li>
<li><b>The form of the failure follows the task.</b> Question answering replaces one item (Fisher's Iris, 100 for 1000, WebQuestions for WebQSP). Summaries invent a fact or loop (a 2002 date, a street accident, a repeated paragraph). Code completion writes the most common name for the slot (<code>created_at</code>, <code>AsyncTask</code>). In every benchmark the model writes a fluent answer; it never says that it is missing information.</li>
<li><b>Lost evidence causes most hard failures; many medium failures are unstable.</b> Table 7.4 gives the swap results. Putting the evidence back fixes 38 of the 46 failing (method, example) pairs. In 28 of them at most one of the five random swaps also fixes the answer, so the lost evidence is the cause. The head count misses some of these: in Qasper H2 and LCC M2 the failing methods keep the evidence in as many heads as the winners, and the swap still fixes them. In the medium examples of MultiNews (Ada-SnapKV in M1-M3) and LCC (M1, M3), random swaps fix the answer in 2 to 5 of 5 runs. Those answers flip with small changes to the cache, even random ones.</li>
<li><b>Some failures are not about the marked evidence.</b> MultiNews H1 stays wrong in every swap. In LCC M1 the restored comment loses to a near sibling function, and in LCC H1 PyramidKV and HeadKV-R2 keep their answer. These failures depend on more than the marked evidence.</li>
<li><b>Loops can come from missing evidence.</b> In MultiNews H2 the three failing summaries state the firing and then repeat. Put back the evidence and none of them repeats; 13 of 15 random runs still do. In this example the repetition depends on what the cache lost.</li>
<li><b>Averages hide all of this.</b> Mean F1, ROUGE-L and edit similarity move by a few points or even rise. LCC edit similarity is higher for every compressed method than for FullKV, while three of them have fewer exactly correct lines. The errors are visible only when one reads the answers.</li>
</ul>
<h3>7.4 Evidence-swap results</h3>
<table>
<tr><th>Benchmark</th><th class="n">Failing pairs tested</th><th class="n">Fixed by the evidence swap</th><th class="n">Evidence is the cause (fixed, at most 1 of 5 random swaps)</th><th class="n">Random runs that fix the answer</th></tr>
<tr><td>Qasper</td><td class="n">16</td><td class="n">16</td><td class="n">14</td><td class="n">5 of 80</td></tr>
<tr><td>MultiNews</td><td class="n">14</td><td class="n">11</td><td class="n">5</td><td class="n">17 of 70</td></tr>
<tr><td>LCC</td><td class="n">16</td><td class="n">11</td><td class="n">9</td><td class="n">12 of 80</td></tr>
<tr><td><b>All three</b></td><td class="n"><b>46</b></td><td class="n"><b>38</b></td><td class="n"><b>28</b></td><td class="n"><b>34 of 230</b></td></tr>
</table>
<p class="small">A pair is one failing method on one selected example where FullKV is correct. HotpotQA has no failing pair. The labels of every swap run are in <code>four_benchmarks/&lt;benchmark&gt;/swap/swap_labels.json</code>; the identity rerun reproduced the stored answer token for token in all 46 pairs.</p>
"""

LIMITS = """
<div class="box warn"><b>Limits.</b> The examples show how the methods work; they do not estimate accuracy. One model, one budget (16 MiB), one reader for all labels, including the 276 swap runs. A kept token is not necessarily a used token. The swap test restores evidence in all heads at once, so it cannot say which heads matter, and five random controls per pair give a rough baseline, not a significance test. HotpotQA has only 29 eligible inputs and no failing pair to test.</div>
"""
