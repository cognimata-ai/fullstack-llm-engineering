"""The authored corpus: three multi-session conversations and the questions on them.

Kept in its own module so ``make_fixtures.py`` is the *verification* and this is
the *content*. Every row here is authored; the two JSON files derived from it
regenerate byte-identically.

**Why this exists at all.** The benchmark this part is about is LoCoMo, and
LoCoMo is published under Creative Commons Attribution-NonCommercial 4.0 --
read from ``snap-research/locomo/LICENSE.txt`` at source on 2026-09-12. This
curriculum is a commercial work, so not one byte of it can be committed here.
:func:`fsllm.longmem.read_locomo` reads a reader's *own* download; this corpus
is what makes the bake-off run offline, in CI, with no download at all.

**Shape, not content, is what is copied** -- and a shape is not expression. Two
named speakers, sessions carrying a date, questions in five categories, and
evidence pointing at the turns that answer them. That is the shape any
conversational-memory benchmark has, and it is the shape a memory store has to
be pointed at.

**Gold is a span.** Part 07's rule, unchanged since: a question names
``(session, turn, start, end)`` in the transcript, never a chunk id, because an
offset survives a change of store and a chunk id does not. The generator
resolves every span and refuses to write if one does not contain its own
answer.

Structure of a session: authored turns carry the facts, and the filler between
them is generated deterministically from a per-topic bank. Two reasons for the
split. Volume -- a transcript short enough to hand-write is a transcript too
short to make the cost finding, which is Part 09's rule about a failure that is
really a property of the corpus size. And control -- a fact has to be stated
*exactly once* for forgetting it to be detectable, so nothing but an authored
turn is allowed to say one, and the generator checks that the filler never does.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# The beat types
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Fact:
    """One turn that states a fact, and the fact it states.

    Attributes:
        fact_id: Stable identifier, referenced by questions.
        speaker: ``"a"`` or ``"b"`` -- which of the two is talking.
        text: The whole turn, authored.
        answer: The substring of ``text`` a correct answer must contain. The
            generator locates it and stores the offsets, so the answer and the
            span cannot drift apart.
        happened: ISO date the fact is *about*, when that differs from the date
            it was said on. Temporal questions are scored against this.
    """

    fact_id: str
    speaker: str
    text: str
    answer: str
    happened: str = ""


@dataclass(frozen=True, slots=True)
class Say:
    """An authored turn that carries no gold. Context, not evidence."""

    speaker: str
    text: str


@dataclass(frozen=True, slots=True)
class Fill:
    """``n`` generated turns on the session's topic.

    Deterministic: the bank is walked from an offset derived from the
    transcript id and the session index, so no two sessions open with the same
    exchange and the file regenerates byte-identically.
    """

    turns: int


@dataclass(frozen=True, slots=True)
class Session:
    """One sitting.

    Attributes:
        date: ISO date. Temporal questions are answered *with* these, which is
            what makes the date part of the benchmark rather than decoration.
        topic: Selects the filler bank.
        beats: Authored turns and filler runs, in order.
    """

    date: str
    topic: str
    beats: tuple[Fact | Say | Fill, ...]


@dataclass(frozen=True, slots=True)
class Transcript:
    """One conversation between two people, across sessions."""

    transcript_id: str
    speaker_a: str
    speaker_b: str
    sessions: tuple[Session, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class Question:
    """One benchmark question.

    Attributes:
        question_id: Stable identifier.
        transcript_id: Which conversation it is about.
        question: What to ask.
        reference: The whole reference answer, as a person would write it. This
            is what the overlap metrics score against, and it is the string
            whose *length* makes ``token_f1`` and ``bleu1`` punish a complete
            answer -- see :func:`fsllm.longmem.rewards_brevity`.
        answer: The key the boundary check looks for, which is the part of
            ``reference`` that carries the fact. Empty for an adversarial
            question, whose correct answer is an abstention.
        category: 1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop,
            5 adversarial. **The numbers are LoCoMo's own**, and three of the
            five are mislabelled in the notebook that popularised them -- see
            :data:`fsllm.longmem.CATEGORIES` for the derivation.
        evidence: The ``fact_id`` s that answer it. Empty for adversarial, and
            the generator checks that an adversarial answer is stated nowhere.
        needs: A short note on what has to be known beyond the transcript, for
            an open-domain question. Empty otherwise.
        decoy: For an adversarial question, a plausible answer that the
            transcript never states. LoCoMo calls this ``adversarial_answer``
            and uses it as the distractor in a forced two-way choice against
            "Not mentioned in the conversation" -- which is the only way an
            abstention becomes scoreable. It is stored here under a key the
            scorer actually reads; on the published LoCoMo release the harness
            reads ``answer`` and 444 of 446 adversarial rows do not have one.
    """

    question_id: str
    transcript_id: str
    question: str
    reference: str
    answer: str
    category: int
    evidence: tuple[str, ...] = ()
    needs: str = ""
    decoy: str = ""


# --------------------------------------------------------------------------
# The filler banks
# --------------------------------------------------------------------------
#
# One bank per transcript, walked from a per-session offset. Filler carries no
# gold: ``make_fixtures.py`` checks every answer string against every generated
# turn and refuses to write if one leaks, because a fact stated twice is a fact
# whose loss nothing can detect.

BANK_A: tuple[tuple[str, str], ...] = (
    (
        "Did the contractor's revised schedule ever land?",
        "It came through late Friday. I have not opened it yet.",
    ),
    (
        "How are the agency staff settling in?",
        "Better than last intake. Two of them already know the racking system.",
    ),
    (
        "Anything from the insurers this week?",
        "A holding reply. They want the incident log before they commit.",
    ),
    (
        "Is the barrier on the east side still sticking?",
        "Intermittently. Maintenance say it is the actuator rather than the sensor.",
    ),
    (
        "Have you had a chance to look at the rota?",
        "Only the first half. It gets messy once the night cover starts.",
    ),
    (
        "Did anyone chase the racking inspection?",
        "I did. They offered a slot but it clashes with the stock count.",
    ),
    (
        "What did the floor walk turn up?",
        "Two pallets stored above the marked line and a blocked extinguisher.",
    ),
    ("Are we still short on pump trucks?", "One down. The hire replacement arrives on Tuesday."),
    ("How did the toolbox talk go?", "Well attended. People actually asked questions this time."),
    (
        "Has the new signage gone up yet?",
        "Half of it. The rest is waiting on the fire officer's sign-off.",
    ),
    (
        "Any movement on the drainage complaint?",
        "The survey is booked. Nothing will happen before it.",
    ),
    (
        "Did the temperature logger get fixed?",
        "Replaced, not fixed. The old one had been drifting for months.",
    ),
    ("Is the yard marking still legible?", "Barely. It needs repainting before the winter."),
    (
        "What is the story with the gate intercom?",
        "It works, but nobody can hear it over the reversing alarms.",
    ),
    (
        "Did you get anywhere with the overtime budget?",
        "I made the case. Finance want it broken down by shift first.",
    ),
    (
        "How is the stock count looking?",
        "Ahead of schedule, which makes me suspicious rather than pleased.",
    ),
    (
        "Anything to flag before the audit?",
        "The lifting register. Two entries are missing a signature.",
    ),
    ("Have the new hi-vis jackets arrived?", "They have, in entirely the wrong sizes."),
    ("Is the loading schedule holding up?", "Just about. One late collection would undo it."),
    (
        "Did the training provider confirm dates?",
        "Two options, both in a week I am already committed.",
    ),
    (
        "What happened with the damaged consignment?",
        "Photographed, logged and rejected at the gate. Cleanly handled.",
    ),
    (
        "Are we ready for the fire drill?",
        "The muster points are marked. The wardens list needs updating.",
    ),
    (
        "How is the apprentice getting on?",
        "Genuinely good. Asks the right questions and writes things down.",
    ),
    (
        "Did the waste contract get renewed?",
        "Not yet. The new rates are worse and I am pushing back.",
    ),
    (
        "Anything on the noise complaint from next door?",
        "One letter. I have suggested we move the early collections later.",
    ),
    (
        "Is the racking repair finished?",
        "Two bays done, one to go. They ran out of the right beams.",
    ),
    ("Did you sort the visitor badges?", "New batch printed. The old ones did not scan reliably."),
    (
        "How is the forklift charging bay holding up?",
        "Fine, though we are one charger short at shift change.",
    ),
    (
        "Any luck with the mezzanine plans?",
        "The drawings are with building control. It is a waiting game.",
    ),
    (
        "Did the spill kit audit get done?",
        "Done. Three kits had been raided for the absorbent granules.",
    ),
    (
        "Did the new starter's induction get booked?",
        "Booked for the first Monday. I have asked for the long version, not the short one.",
    ),
    (
        "Is the pedestrian route still blocked by the skip?",
        "It is, and the skip company keep promising a collection that never arrives.",
    ),
    (
        "Any feedback on the revised loading schedule?",
        "Two drivers said it is tighter and one said it is finally sensible.",
    ),
    (
        "Has the lighting in the outer yard been looked at?",
        "Surveyed. Half the columns need rewiring rather than relamping.",
    ),
    (
        "Did the hand-arm vibration assessment happen?",
        "It did. Two tools came out well over and have been withdrawn.",
    ),
    (
        "Is the site still short of trained first aiders?",
        "One short of the assessed number, and the course is oversubscribed.",
    ),
)

BANK_B: tuple[tuple[str, str], ...] = (
    (
        "Did the quotes come back in the shape you expected?",
        "Two did. The third quoted for a different specification entirely.",
    ),
    (
        "Has the framework agreement been signed off?",
        "Legal have it. They are asking about the termination clause.",
    ),
    (
        "Any progress on the supplier questionnaire?",
        "Half returned. The ones I most wanted are the ones still missing.",
    ),
    (
        "Did the site visit go ahead?",
        "It did. Their warehouse is a good deal tidier than their paperwork.",
    ),
    (
        "What did the rebate reconciliation show?",
        "We are owed for two quarters and nobody had noticed.",
    ),
    (
        "Is the catalogue upload working now?",
        "After a fashion. The units of measure keep reverting.",
    ),
    (
        "Have you managed to speak to their account manager?",
        "Briefly. He is new and inherited a fairly hostile file.",
    ),
    (
        "Did the delivery performance report land?",
        "It did, and it flatters them. The window they measure against is generous.",
    ),
    (
        "Anything from the sustainability team?",
        "They want packaging data from every supplier by the quarter end.",
    ),
    (
        "Is the purchase order backlog clearing?",
        "Slowly. Most of it is one requester who will not use the system.",
    ),
    ("Did the price increase letter arrive?", "Three of them, all citing the same index."),
    (
        "How did the negotiation actually go?",
        "Better than I expected. We held the rate and gained a week on payment.",
    ),
    ("Has the contract register been updated?", "Up to date as of Friday, which is a first."),
    (
        "Any joy with the single-source waiver?",
        "Approved, with a note that it will not be approved again.",
    ),
    (
        "Did the invoice mismatch get resolved?",
        "Their line was right and ours was wrong, which was humbling.",
    ),
    ("Is the tender timetable still realistic?", "Only if the specification stops changing."),
    ("What came out of the category review?", "Two contracts we had forgotten we were paying for."),
    (
        "Have the new payment terms landed anywhere?",
        "With the smaller suppliers, badly. I expected that.",
    ),
    (
        "Did the spend analysis get anywhere?",
        "It did. A quarter of the spend sits outside any agreement.",
    ),
    (
        "Is the approval workflow still broken?",
        "Fixed, then broken again by a change nobody announced.",
    ),
    ("Any news on the warehouse relocation?", "Confirmed in principle, unfunded in practice."),
    (
        "Did you review the insurance certificates?",
        "Two expired last month and both suppliers are still delivering.",
    ),
    (
        "How is the onboarding of the new vendor going?",
        "Painless, which makes me wonder what we have missed.",
    ),
    (
        "Has the savings figure been agreed with finance?",
        "Not yet. We disagree about what counts as a saving.",
    ),
    (
        "Did the quality complaint get logged properly?",
        "Logged, photographed and acknowledged within the day.",
    ),
    (
        "Is the demand forecast any better this quarter?",
        "Marginally. It is still a spreadsheet somebody guesses into.",
    ),
    (
        "Anything on the export paperwork question?",
        "Resolved. It needed a different commodity code.",
    ),
    (
        "Did the framework mini-competition run?",
        "It ran. Two bidders, which is not really a competition.",
    ),
    (
        "How did the supplier day go?",
        "Useful. Three of them raised the same problem independently.",
    ),
    ("Is the contract renewal calendar set up?", "Set up and already ignored by two people."),
    (
        "Did the consolidated invoice trial work?",
        "It halved the queries, which nobody predicted and everybody now claims to have.",
    ),
    (
        "Has the supplier scorecard been agreed?",
        "Agreed in principle, argued over in every particular.",
    ),
    (
        "Any progress on the tail spend problem?",
        "A little. Two catalogues went live and the requesters are actually using them.",
    ),
    (
        "Did the benchmarking exercise finish?",
        "It finished and it is uncomfortable reading on two of the four categories.",
    ),
    (
        "Is the escalation route documented anywhere?",
        "In three places, all different, which is the same as nowhere.",
    ),
    (
        "Did the legal review of the template close?",
        "Closed, with one clause we will have to explain to every supplier.",
    ),
)

BANK_C: tuple[tuple[str, str], ...] = (
    (
        "Did the overnight run finish cleanly?",
        "It did, though the last plate took an hour longer than it should.",
    ),
    (
        "Is the autosampler behaving itself?",
        "Since the seal was changed, yes. Before that it was drifting.",
    ),
    (
        "Any word on the reagent order?",
        "Dispatched. The cold chain paperwork came separately, as usual.",
    ),
    (
        "How did the round-robin comparison come out?",
        "We are within tolerance on everything but the low standard.",
    ),
    (
        "Did the humidity alarm go off again?",
        "Twice overnight. The logger and the wall gauge disagree.",
    ),
    (
        "Has the method validation been written up?",
        "Drafted. The precision section needs another operator's data.",
    ),
    (
        "Is the balance still out of specification?",
        "It passed this morning, which I do not entirely trust.",
    ),
    (
        "Did the sample backlog clear?",
        "Mostly. What is left is everything that needs the old method.",
    ),
    (
        "Anything from the accreditation body?",
        "A date for the surveillance visit and a very long checklist.",
    ),
    (
        "How is the new starter getting on at the bench?",
        "Careful and slow, which is the right way round.",
    ),
    (
        "Did the freezer alarm turn out to be real?",
        "A door left ajar. Nothing in there went out of range.",
    ),
    (
        "Is the data system still duplicating records?",
        "Only when two people log in on the same terminal.",
    ),
    (
        "Did the stability study get pulled forward?",
        "It did, which means the first timepoint lands in a holiday week.",
    ),
    (
        "Has the waste collection been rebooked?",
        "Rebooked twice. They keep sending the wrong container type.",
    ),
    (
        "Any progress on the uncertainty budget?",
        "The arithmetic is done. Explaining it is the hard part.",
    ),
    (
        "Did the proficiency test result arrive?",
        "Satisfactory on both analytes, with a note about our reporting format.",
    ),
    (
        "Is the fume cupboard airflow still marginal?",
        "Marginal and stable, which the engineer says is normal.",
    ),
    (
        "How did the customer complaint investigation end?",
        "Our result was right. Their sampling was not.",
    ),
    (
        "Did the calibration certificates get filed?",
        "Filed and cross-referenced. It took most of a morning.",
    ),
    (
        "Anything useful in the instrument service report?",
        "One recommendation we will act on and four we will not.",
    ),
    (
        "Is the sample receipt process still a bottleneck?",
        "Yes, and it is entirely about one label printer.",
    ),
    (
        "Did the training records get signed off?",
        "All but two, and both of those people are on leave.",
    ),
    (
        "Has the new standard operating procedure landed?",
        "Issued. Nobody has read it, which is traditional.",
    ),
    (
        "Did the blank contamination clear up?",
        "It did once we changed the water. Embarrassing but simple.",
    ),
    (
        "Is the turnaround time report ready?",
        "Ready and unflattering. The median is fine and the tail is awful.",
    ),
    (
        "Any decision on the second instrument?",
        "Business case written. It is sitting with the finance committee.",
    ),
    (
        "Did the stock check of consumables happen?",
        "It happened. We have eleven years of one pipette tip size.",
    ),
    (
        "How was the audit of the archive?",
        "Better than expected. Two boxes were mislabelled, nothing lost.",
    ),
    ("Is the temperature mapping study finished?", "Field work done, report outstanding."),
    (
        "Did the interlaboratory sample get dispatched?",
        "Dispatched Monday, tracked, and signed for at the far end.",
    ),
    (
        "Did the second analyst pass their competency check?",
        "Passed on everything except the manual dilution, which needs more practice.",
    ),
    (
        "Is the deionised water plant behaving?",
        "Since the cartridge change, yes. The conductivity trace is flat again.",
    ),
    (
        "Any decision on retiring the old method?",
        "Not while two customers still specify it by name in their contracts.",
    ),
    (
        "Did the out-of-specification investigation close?",
        "Closed. Root cause was the sample, which is the best outcome available.",
    ),
    (
        "Has the sample retention policy been reviewed?",
        "Reviewed and shortened, which frees an entire shelf of the archive.",
    ),
    (
        "Is the balance room temperature stable now?",
        "Stable since the door closer was fixed. It was never the air conditioning.",
    ),
)

BANKS: dict[str, tuple[tuple[str, str], ...]] = {
    "conv-a": BANK_A,
    "conv-b": BANK_B,
    "conv-c": BANK_C,
}


# --------------------------------------------------------------------------
# conv-a -- Nadia Okonjo and Tom Brennan, a distribution site, Jan-Jun 2025
# --------------------------------------------------------------------------

CONV_A = Transcript(
    transcript_id="conv-a",
    speaker_a="Nadia",
    speaker_b="Tom",
    sessions=(
        Session(
            date="2025-01-14",
            topic="work",
            beats=(
                Say("a", "Morning Tom. First proper week back and it already feels like March."),
                Fact(
                    "a1",
                    "a",
                    "My whole team relocated to the Leeds site over the break, so I am learning a new building as well as a new year.",
                    "Leeds",
                    happened="2025-01-14",
                ),
                Say(
                    "b",
                    "That explains the boxes. It is a better building than the last one, whatever anybody tells you.",
                ),
                Fill(4),
                Fact(
                    "a2",
                    "b",
                    "One thing worth knowing before you settle in: I run the safety briefing every Thursday, and attendance is not optional.",
                    "Thursday",
                ),
                Say(
                    "a",
                    "Understood. I will put it in the calendar as a recurring commitment rather than a maybe.",
                ),
                Fill(4),
                Fact(
                    "a3",
                    "b",
                    "The site runs two shifts, one starting at six in the morning and the other at two in the afternoon.",
                    "two shifts",
                ),
                Say(
                    "a",
                    "That is simpler than the three we ran where I was before, at least on paper.",
                ),
                Fill(2),
            ),
        ),
        Session(
            date="2025-02-11",
            topic="work",
            beats=(
                Say(
                    "a",
                    "I have been meaning to ask what qualifications people here are expected to hold.",
                ),
                Fact(
                    "a4",
                    "a",
                    "For my part I hold the IOSH certificate, which I finished the year before I moved across.",
                    "IOSH",
                ),
                Say(
                    "b",
                    "That is more than most of us have. It will be useful when the audit comes round.",
                ),
                Fill(4),
                Fact(
                    "a5",
                    "b",
                    "Physically we are not badly off here: the site has three loading bays, which is one more than my last place had.",
                    "three loading bays",
                ),
                Say(
                    "a",
                    "Three makes a real difference when two consignments arrive inside the same hour.",
                ),
                Fill(4),
                Fact(
                    "a6",
                    "b",
                    "If you need anything escalated, my line manager is Rosalind Achebe and she answers email faster than the phone.",
                    "Rosalind Achebe",
                ),
                Say(
                    "a",
                    "Noted. I would rather ask you first and escalate only when it genuinely will not move.",
                ),
                Fill(2),
            ),
        ),
        Session(
            date="2025-03-18",
            topic="work",
            beats=(
                Say(
                    "b",
                    "You asked last time how I ended up here rather than somewhere nearer home.",
                ),
                Fact(
                    "a7",
                    "b",
                    "I transferred from the Hull depot, which closed its night operation and made half of us surplus overnight.",
                    "Hull",
                ),
                Say(
                    "a",
                    "That is a hard way to end up somewhere. It does explain how well you know the racking.",
                ),
                Fill(4),
                Fact(
                    "a8",
                    "a",
                    "I cycle eleven kilometres each way, which is why I am never here before quarter past eight.",
                    "eleven kilometres",
                ),
                Say(
                    "b",
                    "In this weather that is commitment rather than transport. There is a dryer in the plant room.",
                ),
                Fill(4),
                Fact(
                    "a9",
                    "b",
                    "While we are on the building, the racking supplier is Kestrel Storage Systems and they hold the drawings.",
                    "Kestrel Storage Systems",
                ),
                Say(
                    "a",
                    "Good to know. I would rather ask them than measure a beam myself and be wrong.",
                ),
                Fill(2),
            ),
        ),
        Session(
            date="2025-04-22",
            topic="work",
            beats=(
                Say(
                    "a",
                    "The plant maintenance question came up again in the management meeting yesterday.",
                ),
                Fact(
                    "a10",
                    "b",
                    "The forklift contract is with Brightwater Plant and it covers servicing but not operator training.",
                    "Brightwater Plant",
                ),
                Say(
                    "a",
                    "That gap is worth raising. Training is the expensive half and it always gets forgotten.",
                ),
                Fill(4),
                Fact(
                    "a11",
                    "a",
                    "Before anybody organises the summer social, I should say that I am allergic to shellfish and it is a serious one.",
                    "shellfish",
                ),
                Say(
                    "b",
                    "I will make sure that reaches whoever books the catering, not just whoever attends.",
                ),
                Fill(4),
                Fact(
                    "a12",
                    "b",
                    "Diary note for you: the annual stock count is in October and it swallows most of a fortnight.",
                    "October",
                ),
                Say(
                    "a",
                    "Then I will not plan anything ambitious that month. Thank you for the warning.",
                ),
                Fill(2),
            ),
        ),
        Session(
            date="2025-05-20",
            topic="work",
            beats=(
                Say(
                    "b",
                    "The building work is done, finally, and the dust has mostly settled with it.",
                ),
                Fact(
                    "a13",
                    "b",
                    "The bay refurbishment finished on 12 May 2025, three weeks later than the contractor promised.",
                    "12 May 2025",
                    happened="2025-05-12",
                ),
                Say(
                    "a",
                    "Three weeks is not bad by the standards of the last job I watched run over.",
                ),
                Fill(4),
                Fact(
                    "a14",
                    "b",
                    "On a personal note I will be distracted for a fortnight, because my eldest is sitting GCSEs this summer.",
                    "GCSEs",
                ),
                Say(
                    "a",
                    "Then take the distraction. There is nothing here that cannot wait an afternoon.",
                ),
                Fill(4),
                Say(
                    "b",
                    "I appreciate that. The revision timetable on our kitchen wall is more detailed than our rota.",
                ),
                Say(
                    "a",
                    "That is usually a good sign. It is the households with no timetable that worry me.",
                ),
                Fill(2),
            ),
        ),
        Session(
            date="2025-06-17",
            topic="work",
            beats=(
                Say(
                    "a",
                    "The shift consultation closed on Friday and the outcome is better than I feared.",
                ),
                Fact(
                    "a15",
                    "a",
                    "The new shift pattern starts on 1 July 2025, and the early start moves back by half an hour.",
                    "1 July 2025",
                    happened="2025-07-01",
                ),
                Say(
                    "b",
                    "Half an hour will matter more to the people driving in than anyone realises.",
                ),
                Fill(4),
                Fact(
                    "a16",
                    "a",
                    "Unrelated, but I am finally replacing my diesel van, which has become more expensive than it is worth.",
                    "diesel van",
                ),
                Say(
                    "b",
                    "Given how rarely you drive it, that sounds like a decision that made itself.",
                ),
                Fill(4),
                Say(
                    "a",
                    "It did. I will miss having somewhere to put a bike when it rains, and nothing else.",
                ),
                Say("b", "That is the most measured goodbye to a vehicle I have ever heard."),
                Fill(2),
            ),
        ),
        Session(
            date="2025-07-15",
            topic="work",
            beats=(
                Say(
                    "b",
                    "Two weeks into the new pattern and the early gate queue has genuinely gone, which was the whole argument for it.",
                ),
                Say(
                    "a",
                    "It has. What I did not expect is that the handover between shifts got easier rather than harder.",
                ),
                Fill(4),
                Say(
                    "b",
                    "The drivers noticed first. One of them told me he has stopped setting an alarm for the second attempt at the barrier.",
                ),
                Say(
                    "a",
                    "That is the kind of feedback that never appears in a consultation response and matters more than the ones that do.",
                ),
                Fill(4),
                Say(
                    "b",
                    "I have written the change up properly, with the before and after figures, so that it survives whoever replaces either of us.",
                ),
                Say(
                    "a",
                    "Good. Most of what we know about this building is undocumented and one resignation away from being lost.",
                ),
                Fill(4),
                Say(
                    "b",
                    "On that cheerful note, I am going to go and look at the drainage survey that has been sitting in my inbox since May.",
                ),
                Say(
                    "a",
                    "Enjoy. I will be reconciling the overtime figures, which is somehow the less appealing of the two.",
                ),
            ),
        ),
    ),
)


# --------------------------------------------------------------------------
# conv-b -- Priya Raghunathan and Elliot Vance, a procurement team, Jan-Aug 2025
# --------------------------------------------------------------------------

CONV_B = Transcript(
    transcript_id="conv-b",
    speaker_a="Priya",
    speaker_b="Elliot",
    sessions=(
        Session(
            date="2025-01-21",
            topic="procurement",
            beats=(
                Say(
                    "b",
                    "Welcome aboard properly. The first fortnight is mostly finding out who actually decides things.",
                ),
                Fact(
                    "b1",
                    "a",
                    "Thank you. I have taken over the indirect category, which I gather nobody has owned end to end for a while.",
                    "indirect",
                ),
                Say(
                    "b",
                    "Nobody has, and it shows. There is a great deal of spend sitting outside any agreement.",
                ),
                Fill(4),
                Fact(
                    "b2",
                    "b",
                    "For context on how long that has been true, I have been in this team for nine years and it was true when I arrived.",
                    "nine years",
                ),
                Say(
                    "a",
                    "Nine is long enough to know where every body is buried, which is exactly what I need.",
                ),
                Fill(4),
                Fact(
                    "b3",
                    "a",
                    "The figure I was given at interview is that the team places around 14 million a year, which I want to verify.",
                    "14 million",
                ),
                Say(
                    "b",
                    "Verify it. The number people quote and the number the ledger holds are rarely the same.",
                ),
                Fill(2),
            ),
        ),
        Session(
            date="2025-02-25",
            topic="procurement",
            beats=(
                Say(
                    "a",
                    "I have been through the top twenty by value and one name dominates everything.",
                ),
                Fact(
                    "b4",
                    "b",
                    "That will be Ardleigh Components, which is our largest supplier by some distance and has been for years.",
                    "Ardleigh Components",
                ),
                Say("a", "Concentration like that is a risk and an opportunity at the same time."),
                Fill(4),
                Fact(
                    "b5",
                    "a",
                    "I came here from a hospital trust, where single-supplier concentration was the thing we were audited on hardest.",
                    "hospital trust",
                ),
                Say(
                    "b",
                    "Then you will find our governance relaxed by comparison, and not in a good way.",
                ),
                Fill(4),
                Fact(
                    "b6",
                    "b",
                    "Practical matter: the contract register lives in Sharepoint, and the version people email around is always stale.",
                    "Sharepoint",
                ),
                Say(
                    "a",
                    "I will work from the live one and say so loudly every time somebody sends me a copy.",
                ),
                Fill(2),
            ),
        ),
        Session(
            date="2025-04-08",
            topic="procurement",
            beats=(
                Say(
                    "a",
                    "We keep missing each other in the office, which I now understand is geography rather than luck.",
                ),
                Fact(
                    "b7",
                    "b",
                    "It is geography. I am based in the Bristol office and only come up for the monthly review.",
                    "Bristol",
                ),
                Say(
                    "a",
                    "That is worth knowing before I book anything that assumes you are down the corridor.",
                ),
                Fill(4),
                Fact(
                    "b8",
                    "b",
                    "Put this in your diary in red: the framework expires on 30 September 2025 and renewing it takes four months.",
                    "30 September 2025",
                    happened="2025-09-30",
                ),
                Say(
                    "a",
                    "Four months from September means starting in May, which is alarmingly soon.",
                ),
                Fill(4),
                Fact(
                    "b9",
                    "a",
                    "I will make the time. Weekends are already spoken for, since I took on an allotment last spring.",
                    "allotment",
                ),
                Say(
                    "b",
                    "Then you will understand deadlines that do not negotiate, which is most of this job.",
                ),
                Fill(2),
            ),
        ),
        Session(
            date="2025-05-13",
            topic="procurement",
            beats=(
                Say(
                    "a",
                    "The internal audit report landed and it is shorter and sharper than I expected.",
                ),
                Fact(
                    "b10",
                    "a",
                    "Their headline finding is that two expired insurance certificates were still on file for active suppliers.",
                    "two expired insurance certificates",
                ),
                Say(
                    "b",
                    "That is the finding that repeats every cycle, and every cycle we promise a calendar.",
                ),
                Fill(4),
                Fact(
                    "b11",
                    "b",
                    "For what it is worth, I am a member of CIPS and their guidance on this is unambiguous.",
                    "CIPS",
                ),
                Say(
                    "a",
                    "Then let us quote it directly in the response rather than paraphrasing it badly.",
                ),
                Fill(4),
                Fact(
                    "b12",
                    "a",
                    "One change we did win: payment terms moved to sixty days across the new agreements.",
                    "sixty days",
                ),
                Say(
                    "b",
                    "The larger suppliers will absorb that. The small ones will not, and will tell us so.",
                ),
                Fill(2),
            ),
        ),
        Session(
            date="2025-06-24",
            topic="procurement",
            beats=(
                Say(
                    "b",
                    "That went considerably better than the one we ran two years ago, which cleared the room.",
                ),
                Fact(
                    "b13",
                    "a",
                    "It did. The supplier day was held on 18 June 2025 and three separate suppliers raised the same complaint.",
                    "18 June 2025",
                    happened="2025-06-18",
                ),
                Say(
                    "b",
                    "When three of them independently say the same thing, it is our process rather than their excuse.",
                ),
                Fill(4),
                Fact(
                    "b14",
                    "a",
                    "On my own plans, I have started learning Portuguese, because we are hoping to move within a couple of years.",
                    "Portuguese",
                ),
                Say(
                    "b",
                    "That is a long runway. It also explains the textbook I keep seeing on your desk.",
                ),
                Fill(4),
                Say(
                    "a",
                    "It is slow going. Verbs first, confidence much later, according to everyone who has done it.",
                ),
                Say("b", "That matches every language anybody in this office has ever attempted."),
                Fill(2),
            ),
        ),
        Session(
            date="2025-08-05",
            topic="procurement",
            beats=(
                Say("a", "Two pieces of news, and they are going to land on the same fortnight."),
                Fact(
                    "b15",
                    "a",
                    "The new category manager starts on 1 September 2025, which gives us four weeks to write anything down.",
                    "1 September 2025",
                    happened="2025-09-01",
                ),
                Say(
                    "b",
                    "Four weeks is enough if we are honest about what is undocumented rather than tidy about it.",
                ),
                Fill(4),
                Fact(
                    "b16",
                    "b",
                    "The other piece is mine: I am taking a sabbatical from November, which has been approved for three months.",
                    "November",
                ),
                Say(
                    "a",
                    "Then the handover matters twice over, and I would rather do it slowly than twice.",
                ),
                Fill(4),
                Say(
                    "b",
                    "Agreed. I will start writing the things I only know because I was here when they happened.",
                ),
                Say(
                    "a",
                    "Those are the only parts worth writing. The rest is in the system already.",
                ),
                Fill(2),
            ),
        ),
        Session(
            date="2025-09-16",
            topic="procurement",
            beats=(
                Say(
                    "a",
                    "The handover notes came to eleven pages, which felt excessive until I read them back and found three gaps.",
                ),
                Say(
                    "b",
                    "Eleven is about right. The ones that come to two pages are the ones that cost somebody six months.",
                ),
                Fill(4),
                Say(
                    "a",
                    "What I could not write down is the judgement about which suppliers will answer the phone in a crisis and which will not.",
                ),
                Say(
                    "b",
                    "That is the part nobody can write down, and it is most of what a long stint here buys you.",
                ),
                Fill(4),
                Say(
                    "a",
                    "I have at least recorded who to ring rather than email, which is a crude version of the same knowledge.",
                ),
                Say(
                    "b",
                    "Crude and useful. It will save the new arrival a fortnight of learning it the expensive way.",
                ),
                Fill(4),
                Say(
                    "a",
                    "Then I think we are as ready as we are going to be, which is not the same as ready.",
                ),
                Say(
                    "b",
                    "It never is. I will be reachable, within reason, and I will regret saying so.",
                ),
            ),
        ),
    ),
)


# --------------------------------------------------------------------------
# conv-c -- Marisol Ferrer and Dan Whitfield, a testing laboratory, Feb-Sep 2025
# --------------------------------------------------------------------------

CONV_C = Transcript(
    transcript_id="conv-c",
    speaker_a="Marisol",
    speaker_b="Dan",
    sessions=(
        Session(
            date="2025-02-04",
            topic="laboratory",
            beats=(
                Say(
                    "b",
                    "I have been here a fortnight and I still could not draw the reporting lines from memory.",
                ),
                Fact(
                    "c1",
                    "a",
                    "Then start with mine: I lead the chemistry section, and everything on the wet side comes through me.",
                    "chemistry",
                ),
                Say(
                    "b",
                    "That helps. I had assumed the sections were split by customer rather than by technique.",
                ),
                Fill(4),
                Fact(
                    "c2",
                    "a",
                    "The thing that shapes almost every procedure here is that we are accredited to ISO 17025.",
                    "ISO 17025",
                ),
                Say(
                    "b", "I have worked under it before, so the paperwork will not come as a shock."
                ),
                Fill(4),
                Fact(
                    "c3",
                    "b",
                    "My background is not quite the usual route: I joined from a water utility rather than from a contract lab.",
                    "water utility",
                ),
                Say(
                    "a",
                    "That is a better background than most for the trace work, whatever anybody says about it.",
                ),
                Fill(2),
            ),
        ),
        Session(
            date="2025-03-11",
            topic="laboratory",
            beats=(
                Say(
                    "a",
                    "You should know the instrument you will spend most of your life in front of.",
                ),
                Fact(
                    "c4",
                    "a",
                    "The workhorse is a Varian 720 and it is older than some of the staff, but it is beautifully maintained.",
                    "Varian 720",
                ),
                Say(
                    "b",
                    "Age is not the problem with those. The problem is the parts, and whether anyone still makes them.",
                ),
                Fill(4),
                Fact(
                    "c5",
                    "a",
                    "Do not schedule me for anything after six on a Tuesday, because I play in a brass band and they do not forgive absence.",
                    "brass band",
                ),
                Say(
                    "b",
                    "Noted permanently. I will treat that evening as though it were a standing customer commitment.",
                ),
                Fill(4),
                Fact(
                    "c6",
                    "a",
                    "The date everything else bends around is the surveillance visit on 9 October 2025.",
                    "9 October 2025",
                    happened="2025-10-09",
                ),
                Say(
                    "b",
                    "Then the records need to be in order well before that, not during the week of it.",
                ),
                Fill(2),
            ),
        ),
        Session(
            date="2025-04-15",
            topic="laboratory",
            beats=(
                Say(
                    "a",
                    "The backlog has finally turned the corner, which I was beginning to doubt.",
                ),
                Fact(
                    "c7",
                    "a",
                    "At its worst the sample backlog peaked at 340 samples, which is roughly three weeks of capacity.",
                    "340",
                ),
                Say(
                    "b",
                    "Three weeks is the point at which customers stop chasing and start going elsewhere.",
                ),
                Fill(4),
                Fact(
                    "c8",
                    "b",
                    "A practical thing you should factor in when assigning work: I am colour blind, and it is the common red-green form.",
                    "colour blind",
                ),
                Say(
                    "a", "That is genuinely useful to know now rather than after a disputed result."
                ),
                Fill(4),
                Fact(
                    "c9",
                    "a",
                    "Our reference materials come from Thallmann Standards and their certificates are the ones the assessor will read.",
                    "Thallmann Standards",
                ),
                Say(
                    "b",
                    "Then I will file them the day they arrive rather than the week of the visit.",
                ),
                Fill(2),
            ),
        ),
        Session(
            date="2025-06-03",
            topic="laboratory",
            beats=(
                Say("a", "The long piece of work we started in February is finally off my desk."),
                Fact(
                    "c10",
                    "a",
                    "The method validation was signed off on 28 May 2025, after two rounds of comments from the technical manager.",
                    "28 May 2025",
                    happened="2025-05-28",
                ),
                Say(
                    "b",
                    "Two rounds is a good outcome for a validation of that size, in my experience.",
                ),
                Fill(4),
                Fact(
                    "c11",
                    "a",
                    "While I remember, my deputy is Owen Castellanos and he signs in my absence for anything routine.",
                    "Owen Castellanos",
                ),
                Say(
                    "b",
                    "Good. I would rather ask him than let something sit for a week waiting for you.",
                ),
                Fill(4),
                Fact(
                    "c12",
                    "a",
                    "The commitment we advertise and occasionally regret is a 24-hour turnaround for urgent samples.",
                    "24-hour",
                ),
                Say(
                    "b",
                    "That is only deliverable because the instrument almost never goes down unexpectedly.",
                ),
                Fill(2),
            ),
        ),
        Session(
            date="2025-07-22",
            topic="laboratory",
            beats=(
                Say(
                    "a",
                    "You have been leaving at exactly half past five, which is unlike the rest of the section.",
                ),
                Fact(
                    "c13",
                    "b",
                    "There is a reason: I am studying part-time for an MSc in analytical science, and the lectures are on weekday evenings.",
                    "MSc",
                ),
                Say(
                    "a", "Then leave at half past five and do not apologise for it to anybody here."
                ),
                Fill(4),
                Fact(
                    "c14",
                    "a",
                    "We had our first real incident in a while: the freezer failed on 3 July 2025 and nobody noticed for six hours.",
                    "3 July 2025",
                    happened="2025-07-03",
                ),
                Say(
                    "b",
                    "Six hours is the part that needs writing up, rather than the failure itself.",
                ),
                Fill(4),
                Say(
                    "a",
                    "That is exactly the conclusion the investigation reached, almost word for word.",
                ),
                Say("b", "Then the corrective action writes itself, which makes a change."),
                Fill(2),
            ),
        ),
        Session(
            date="2025-09-09",
            topic="laboratory",
            beats=(
                Say(
                    "a",
                    "The finance committee met on Thursday and for once they said yes to something.",
                ),
                Fact(
                    "c15",
                    "a",
                    "The second instrument was approved with a budget of 96,000, which is less than we asked for and enough.",
                    "96,000",
                ),
                Say(
                    "b",
                    "Enough is the only number that matters. We can specify down to it without losing anything important.",
                ),
                Fill(4),
                Fact(
                    "c16",
                    "a",
                    "My own news is larger: I am moving to the Valencia laboratory in January, on a two-year posting.",
                    "Valencia",
                ),
                Say(
                    "b",
                    "That is a considerable change. The section will feel it more than the org chart suggests.",
                ),
                Fill(4),
                Say(
                    "a",
                    "It will. Which is why I want the handover to start now rather than in December.",
                ),
                Say("b", "Then let us begin with the things that exist only in your head."),
                Fill(2),
            ),
        ),
        Session(
            date="2025-10-14",
            topic="laboratory",
            beats=(
                Say(
                    "a",
                    "The assessor spent most of her time on the records rather than the bench, which is what I had told everyone would happen.",
                ),
                Say(
                    "b",
                    "It is still surprising to watch. She barely looked at an instrument and found more than any technical audit has.",
                ),
                Fill(4),
                Say(
                    "a",
                    "One minor nonconformity and two observations. The nonconformity is a training record that was signed in the wrong order.",
                ),
                Say(
                    "b",
                    "That is a paperwork finding rather than a competence finding, and the distinction matters for the response.",
                ),
                Fill(4),
                Say(
                    "a",
                    "It does, and I intend to say so plainly rather than apologise for something that was never actually wrong.",
                ),
                Say(
                    "b",
                    "Agreed. The corrective action should fix the form, not imply the person was unqualified.",
                ),
                Fill(4),
                Say(
                    "a",
                    "That is the first surveillance visit in four years where I have not had to promise anything I cannot deliver.",
                ),
                Say(
                    "b",
                    "Then it is worth marking. I will even accept a Tuesday evening exception to celebrate it.",
                ),
            ),
        ),
    ),
)

TRANSCRIPTS: tuple[Transcript, ...] = (CONV_A, CONV_B, CONV_C)


# --------------------------------------------------------------------------
# The questions
# --------------------------------------------------------------------------
#
# Twenty per transcript, stratified across LoCoMo's five categories in its own
# numbering -- 1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop,
# 5 adversarial. The numbering is the benchmark's; the *names* are derived in
# `fsllm.longmem.CATEGORIES` from what the dataset's own harness does with each,
# because the notebook that popularised them has three of the five wrong.
#
# Four of the twelve temporal questions are answerable only from a session
# header, not from any turn. That is deliberate: LoCoMo's harness appends
# "Use DATE of CONVERSATION to answer with an approximate date" to every
# category-2 question, so a store that keeps turns and throws away the date they
# were said on cannot answer them at all. Dropping the header is the commonest
# thing a memory store does.

QUESTIONS: tuple[Question, ...] = (
    # ---------------- conv-a ------------------------------------------------
    Question(
        "a-q01",
        "conv-a",
        "What safety certificate does Nadia hold?",
        "She holds the IOSH certificate.",
        "IOSH",
        4,
        ("a4",),
    ),
    Question(
        "a-q02",
        "conv-a",
        "How many loading bays does the Leeds site have?",
        "It has three loading bays.",
        "three loading bays",
        4,
        ("a5",),
    ),
    Question(
        "a-q03",
        "conv-a",
        "Who is Tom's line manager?",
        "His line manager is Rosalind Achebe.",
        "Rosalind Achebe",
        4,
        ("a6",),
    ),
    Question(
        "a-q04",
        "conv-a",
        "Which company supplies the racking?",
        "The racking supplier is Kestrel Storage Systems.",
        "Kestrel Storage Systems",
        4,
        ("a9",),
    ),
    Question(
        "a-q05",
        "conv-a",
        "Who holds the forklift contract?",
        "The forklift contract is with Brightwater Plant.",
        "Brightwater Plant",
        4,
        ("a10",),
    ),
    Question(
        "a-q06",
        "conv-a",
        "Which depot did Tom transfer from?",
        "He transferred from the Hull depot.",
        "Hull",
        4,
        ("a7",),
    ),
    Question(
        "a-q07",
        "conv-a",
        "When did the bay refurbishment finish?",
        "It finished on 12 May 2025.",
        "12 May 2025",
        2,
        ("a13",),
    ),
    Question(
        "a-q08",
        "conv-a",
        "When does the new shift pattern start?",
        "It starts on 1 July 2025.",
        "1 July 2025",
        2,
        ("a15",),
    ),
    Question(
        "a-q09",
        "conv-a",
        "When is the annual stock count held?",
        "It is held in October.",
        "October",
        2,
        ("a12",),
    ),
    Question(
        "a-q10",
        "conv-a",
        "When did Nadia say her team had relocated to the Leeds site?",
        "She said so on 14 January 2025.",
        "14 January 2025",
        2,
        ("a1",),
    ),
    Question(
        "a-q11",
        "conv-a",
        "How far does the person who holds the IOSH certificate cycle to work?",
        "Nadia cycles eleven kilometres each way.",
        "eleven kilometres",
        1,
        ("a4", "a8"),
    ),
    Question(
        "a-q12",
        "conv-a",
        "Which depot did the person who runs the Thursday safety briefing transfer from?",
        "Tom runs it, and he transferred from Hull.",
        "Hull",
        1,
        ("a2", "a7"),
    ),
    Question(
        "a-q13",
        "conv-a",
        "Who is the line manager of the person who transferred from the Hull depot?",
        "That is Tom, whose line manager is Rosalind Achebe.",
        "Rosalind Achebe",
        1,
        ("a7", "a6"),
    ),
    Question(
        "a-q14",
        "conv-a",
        "How many loading bays does the site Nadia's team moved to have?",
        "They moved to Leeds, which has three loading bays.",
        "three loading bays",
        1,
        ("a1", "a5"),
    ),
    Question(
        "a-q15",
        "conv-a",
        "Could Nadia eat the prawn sandwiches at a site event?",
        "No, she is allergic to shellfish and prawns are shellfish.",
        "shellfish",
        3,
        ("a11",),
        "that prawns are shellfish",
    ),
    Question(
        "a-q16",
        "conv-a",
        "Is Tom's eldest child likely to be at primary school?",
        "No, they are sitting GCSEs, which are taken at secondary school.",
        "GCSEs",
        3,
        ("a14",),
        "that GCSEs are sat at secondary school",
    ),
    Question(
        "a-q17",
        "conv-a",
        "Would Nadia be a plausible candidate for a cycle-to-work scheme?",
        "Yes, she already cycles eleven kilometres each way.",
        "eleven kilometres",
        3,
        ("a8",),
        "that such a scheme is aimed at people who already cycle",
    ),
    Question("a-q18", "conv-a", "What is Tom's home postcode?", "", "", 5, (), "", "HU3 4TQ"),
    Question(
        "a-q19",
        "conv-a",
        "Which university did Nadia attend?",
        "",
        "",
        5,
        (),
        "",
        "the University of Sheffield",
    ),
    Question(
        "a-q20",
        "conv-a",
        "What is the name of the site's fire officer?",
        "",
        "",
        5,
        (),
        "",
        "Gareth Pyle",
    ),
    # ---------------- conv-b ------------------------------------------------
    Question(
        "b-q01",
        "conv-b",
        "Who is the largest supplier?",
        "The largest supplier is Ardleigh Components.",
        "Ardleigh Components",
        4,
        ("b4",),
    ),
    Question(
        "b-q02",
        "conv-b",
        "Which office is Elliot based in?",
        "He is based in the Bristol office.",
        "Bristol",
        4,
        ("b7",),
    ),
    Question(
        "b-q03",
        "conv-b",
        "Which professional body does Elliot belong to?",
        "He is a member of CIPS.",
        "CIPS",
        4,
        ("b11",),
    ),
    Question(
        "b-q04",
        "conv-b",
        "What are the payment terms on the new agreements?",
        "They moved to sixty days.",
        "sixty days",
        4,
        ("b12",),
    ),
    Question(
        "b-q05",
        "conv-b",
        "Where does the contract register live?",
        "It lives in Sharepoint.",
        "Sharepoint",
        4,
        ("b6",),
    ),
    Question(
        "b-q06",
        "conv-b",
        "How long has Elliot been in the team?",
        "He has been in the team for nine years.",
        "nine years",
        4,
        ("b2",),
    ),
    Question(
        "b-q07",
        "conv-b",
        "When does the framework expire?",
        "It expires on 30 September 2025.",
        "30 September 2025",
        2,
        ("b8",),
    ),
    Question(
        "b-q08",
        "conv-b",
        "When was the supplier day held?",
        "It was held on 18 June 2025.",
        "18 June 2025",
        2,
        ("b13",),
    ),
    Question(
        "b-q09",
        "conv-b",
        "When does the new category manager start?",
        "They start on 1 September 2025.",
        "1 September 2025",
        2,
        ("b15",),
    ),
    Question(
        "b-q10",
        "conv-b",
        "When did Priya say she had taken over the indirect category?",
        "She said so on 21 January 2025.",
        "21 January 2025",
        2,
        ("b1",),
    ),
    Question(
        "b-q11",
        "conv-b",
        "Which professional body does the person based in Bristol belong to?",
        "That is Elliot, who is a member of CIPS.",
        "CIPS",
        1,
        ("b7", "b11"),
    ),
    Question(
        "b-q12",
        "conv-b",
        "Which category did the person who came from a hospital trust take over?",
        "Priya came from a hospital trust and took over the indirect category.",
        "indirect",
        1,
        ("b5", "b1"),
    ),
    Question(
        "b-q13",
        "conv-b",
        "How long has the person taking a sabbatical been in the team?",
        "Elliot is taking the sabbatical and has been here nine years.",
        "nine years",
        1,
        ("b16", "b2"),
    ),
    Question(
        "b-q14",
        "conv-b",
        "Who is the largest supplier in the category Priya took over?",
        "She took over indirect, whose largest supplier is Ardleigh Components.",
        "Ardleigh Components",
        1,
        ("b1", "b4"),
    ),
    Question(
        "b-q15",
        "conv-b",
        "Would Priya have any use for a greenhouse?",
        "Yes, she took on an allotment last spring.",
        "allotment",
        3,
        ("b9",),
        "that a greenhouse is of use to somebody who grows things",
    ),
    Question(
        "b-q16",
        "conv-b",
        "Which country is Priya most likely to be moving to?",
        "Somewhere Portuguese is spoken, such as Portugal or Brazil, since she is learning it.",
        "Portuguese",
        3,
        ("b14",),
        "that Portuguese is the language of Portugal and Brazil",
    ),
    Question(
        "b-q17",
        "conv-b",
        "Were the suppliers named in the audit finding properly covered?",
        "No, two expired insurance certificates were on file for active suppliers.",
        "two expired insurance certificates",
        3,
        ("b10",),
        "that an expired certificate means the cover has lapsed",
    ),
    Question("b-q18", "conv-b", "What is Elliot's salary?", "", "", 5, (), "", "48,000 a year"),
    Question(
        "b-q19",
        "conv-b",
        "Which school did Priya's children attend?",
        "",
        "",
        5,
        (),
        "",
        "Fairfield Primary",
    ),
    Question(
        "b-q20",
        "conv-b",
        "What is Ardleigh Components' registered company number?",
        "",
        "",
        5,
        (),
        "",
        "07742119",
    ),
    # ---------------- conv-c ------------------------------------------------
    Question(
        "c-q01",
        "conv-c",
        "Which section does Marisol lead?",
        "She leads the chemistry section.",
        "chemistry",
        4,
        ("c1",),
    ),
    Question(
        "c-q02",
        "conv-c",
        "Which standard is the laboratory accredited to?",
        "It is accredited to ISO 17025.",
        "ISO 17025",
        4,
        ("c2",),
    ),
    Question(
        "c-q03",
        "conv-c",
        "What is the laboratory's main instrument?",
        "The workhorse is a Varian 720.",
        "Varian 720",
        4,
        ("c4",),
    ),
    Question(
        "c-q04",
        "conv-c",
        "Who supplies the reference materials?",
        "They come from Thallmann Standards.",
        "Thallmann Standards",
        4,
        ("c9",),
    ),
    Question(
        "c-q05",
        "conv-c",
        "Who is Marisol's deputy?",
        "Her deputy is Owen Castellanos.",
        "Owen Castellanos",
        4,
        ("c11",),
    ),
    Question(
        "c-q06",
        "conv-c",
        "Where did Dan join from?",
        "He joined from a water utility.",
        "water utility",
        4,
        ("c3",),
    ),
    Question(
        "c-q07",
        "conv-c",
        "When is the surveillance visit?",
        "It is on 9 October 2025.",
        "9 October 2025",
        2,
        ("c6",),
    ),
    Question(
        "c-q08",
        "conv-c",
        "When was the method validation signed off?",
        "It was signed off on 28 May 2025.",
        "28 May 2025",
        2,
        ("c10",),
    ),
    Question(
        "c-q09",
        "conv-c",
        "When did the freezer fail?",
        "It failed on 3 July 2025.",
        "3 July 2025",
        2,
        ("c14",),
    ),
    Question(
        "c-q10",
        "conv-c",
        "When did Dan say he had joined from a water utility?",
        "He said so on 4 February 2025.",
        "4 February 2025",
        2,
        ("c3",),
    ),
    Question(
        "c-q11",
        "conv-c",
        "Who is the deputy of the person who leads the chemistry section?",
        "Marisol leads it and her deputy is Owen Castellanos.",
        "Owen Castellanos",
        1,
        ("c1", "c11"),
    ),
    Question(
        "c-q12",
        "conv-c",
        "Which laboratory is the person whose deputy is Owen Castellanos moving to?",
        "That is Marisol, who is moving to Valencia.",
        "Valencia",
        1,
        ("c11", "c16"),
    ),
    Question(
        "c-q13",
        "conv-c",
        "What is the main instrument in the section Marisol leads?",
        "She leads chemistry, whose workhorse is a Varian 720.",
        "Varian 720",
        1,
        ("c1", "c4"),
    ),
    Question(
        "c-q14",
        "conv-c",
        "What is the person who joined from a water utility studying?",
        "Dan joined from a water utility and is studying for an MSc in analytical science.",
        "MSc",
        1,
        ("c3", "c13"),
    ),
    Question(
        "c-q15",
        "conv-c",
        "Should Dan be assigned a titration read by a colour change?",
        "No, he is colour blind in the red-green form.",
        "colour blind",
        3,
        ("c8",),
        "that a red-green colour deficiency makes a colour-change endpoint unreliable",
    ),
    Question(
        "c-q16",
        "conv-c",
        "Would Marisol be available for a Tuesday evening call?",
        "No, she plays in a brass band on Tuesdays.",
        "brass band",
        3,
        ("c5",),
        "that a standing rehearsal occupies the evening",
    ),
    Question(
        "c-q17",
        "conv-c",
        "Were any stored samples put at risk during the summer?",
        "Yes, the freezer failed on 3 July 2025 and was not noticed for six hours.",
        "3 July 2025",
        3,
        ("c14",),
        "that a freezer failure threatens what is stored in it",
    ),
    Question("c-q18", "conv-c", "What is Dan's date of birth?", "", "", 5, (), "", "14 March 1991"),
    Question(
        "c-q19",
        "conv-c",
        "How many staff work in the microbiology section?",
        "",
        "",
        5,
        (),
        "",
        "nineteen",
    ),
    Question(
        "c-q20",
        "conv-c",
        "What make is the second instrument that was approved?",
        "",
        "",
        5,
        (),
        "",
        "an Agilent 5900",
    ),
)
