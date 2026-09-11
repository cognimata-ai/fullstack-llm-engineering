"""The authored conversation, the probes, and everything a store reads from it.

Kept in its own module so ``make_fixtures.py`` is the verification and this is
the content. Every row here is **authored**; nothing is derived from a model,
and the files that are derived from these rows regenerate byte-identically.

Four sessions of twenty messages. Ten facts, each stated exactly once, placed so
that a window of six reaches one of them, a window of sixteen reaches two, and
only an unbounded buffer reaches all ten. The placement is the experiment: put
every fact in the last six turns and every policy scores 1.000, which is Part
09's rule about a failure that is really a property of the corpus.

One fact supersedes another -- the courier changes at turn 64 -- because a
conversation with no correction cannot exercise a semantic store's
contradiction path at all, and that path is where the interesting defect is.
"""

from __future__ import annotations

# (role, text) in order. Index is position; session is index // 20.
EXCHANGES: tuple[tuple[str, str], ...] = (
    # --- session 0: kickoff and requirements ------------------------------
    ("user", "Morning. I'm Priya Raghunathan and I've just taken over procurement here."),
    ("assistant", "Good morning. Happy to help with procurement -- what are we buying?"),
    ("user", "We're fitting out a new floor with desks, monitor arms and storage units."),
    ("assistant", "Understood: desks, monitor arms and storage units for one new floor."),
    ("user", "The site is our Doncaster office, not the London one."),
    (
        "assistant",
        "Noted, that office. I'll assume every delivery goes there unless you say otherwise.",
    ),
    ("user", "Right. Start by telling me what one desk position actually needs."),
    ("assistant", "A position needs a frame, a top, a monitor arm and a cable tray as a minimum."),
    ("user", "We'll also want under-desk drawers for about half the positions."),
    ("assistant", "Under-desk drawers for roughly half, understood. That becomes a separate line."),
    ("user", "Headcount on that floor is 47 people."),
    ("assistant", "Forty-seven positions, then. That fixes the quantity for frames and tops."),
    ("user", "Do we need to order spare parts as well as the main quantity?"),
    ("assistant", "A spares allowance is usual on a fit-out, typically five per cent of quantity."),
    ("user", "Add a spares line then. What about lead times on the longer items?"),
    ("assistant", "Lead times vary by supplier, and I can pull the current published figures."),
    ("user", "Use Marlingford Freight as the courier for everything on this project."),
    ("assistant", "Understood, that carrier will be used for all consignments on this project."),
    ("user", "Good. Let's stop there for today and pick it up later."),
    ("assistant", "Fine. The notes are here whenever you want to carry on."),
    # --- session 1: budget and vendors ------------------------------------
    ("user", "Back again. Let's talk about money before anything gets ordered."),
    ("assistant", "Happy to. What figure are we working to overall?"),
    ("user", "Finance have been difficult about this particular project."),
    ("assistant", "That is common on fit-outs. What did they come back with?"),
    ("user", "The approved ceiling for the whole fit-out is 18,400 pounds."),
    ("assistant", "Eighteen thousand four hundred, all in. That is tight for this many positions."),
    ("user", "It is tight. Which vendors should we shortlist against it?"),
    ("assistant", "Three are worth a look: Halloway Precision, Northgate and Fleetline."),
    ("user", "Have we used any of those three before on this kind of work?"),
    ("assistant", "The records show two prior orders, both delivered without incident."),
    ("user", "Fine. What is the usual split between the desk line and the storage line?"),
    ("assistant", "Roughly seventy-thirty on a fit-out of this shape, in favour of desks."),
    ("user", "Let's assume that split for now and revisit it when quotes arrive."),
    ("assistant", "Assumed. I will flag it if the quotes come back in a different shape."),
    ("user", "Purchase orders go to Devereux in finance for sign-off."),
    ("assistant", "Understood, that name goes on every purchase order before it is sent."),
    ("user", "And keep me copied on all of them, without exception."),
    ("assistant", "You will be copied on every order that leaves this project."),
    ("user", "That is enough on money for now."),
    ("assistant", "Understood. We can return to it once quotes are in."),
    # --- session 2: logistics ---------------------------------------------
    ("user", "New topic today: delivery logistics into the building."),
    (
        "assistant",
        "Go ahead. Access constraints usually drive the schedule more than lead times do.",
    ),
    ("user", "The building has one goods entrance and we share it with two other tenants."),
    ("assistant", "A shared entrance normally means booking a slot for every consignment."),
    ("user", "Exactly, and the slots are genuinely hard to get hold of."),
    ("assistant", "Then I will plan consolidated deliveries rather than many small ones."),
    ("user", "The delivery bay closes at 15:30 every weekday."),
    ("assistant", "Noted, that cut-off applies on weekdays and nothing arrives after it."),
    ("user", "Anything arriving later than that simply gets turned away at the gate."),
    ("assistant", "Then every consignment needs to arrive comfortably before the cut-off."),
    ("user", "There are also no deliveries at all on the last Friday of each month."),
    (
        "assistant",
        "Understood, that day is blocked every month and I will avoid scheduling into it.",
    ),
    ("user", "How should we handle partial deliveries when a supplier splits an order?"),
    ("assistant", "Consolidate where you can, and accept partials only for the long-lead items."),
    ("user", "That seems sensible enough as a default."),
    ("assistant", "I will note it as the default and raise anything that does not fit."),
    ("user", "Everything structural must carry BS-4419 certification."),
    ("assistant", "Understood, that standard applies to every structural item on the order."),
    ("user", "Right, let's leave logistics there for today."),
    ("assistant", "Fine. Logistics is written up and nothing is outstanding on it."),
    # --- session 3: loose ends --------------------------------------------
    ("user", "Last session. There are a few loose ends to close off."),
    ("assistant", "Go ahead and I will work through them in order."),
    ("user", "We had a problem with the carrier I picked in the first session."),
    ("assistant", "What went wrong with them?"),
    ("user", "Switch the courier to Westbrook Logistics from now on."),
    ("assistant", "Understood, that carrier replaces the previous one on everything outstanding."),
    ("user", "Their rates are better and they actually book the slots properly."),
    ("assistant", "Both good reasons. I will apply the change to orders already placed as well."),
    ("user", "What is the position on the storage units at this point?"),
    (
        "assistant",
        # Deliberately long. Technique 05's entire case against technique 02 is
        # that "one message with a code block might cost thousands of tokens,
        # while a short yes costs one" -- and on a conversation of uniform turns
        # a token budget and a message count are the same policy, so a fixture
        # without one long turn cannot test the claim at all.
        "Storage is the smaller line and the two remaining quotes are close "
        "together. The first covers twelve double-width cupboards with adjustable "
        "shelves, a five-year frame warranty, delivery inside four weeks and "
        "installation on a Saturday at no extra charge. The second covers fourteen "
        "narrower units with fixed shelves, a three-year warranty, delivery inside "
        "two weeks and no installation included. On price the two are within a few "
        "hundred pounds of each other once installation is added back in.",
    ),
    ("user", "Then pick whichever of them arrives soonest."),
    ("assistant", "Understood, earliest arrival wins on the storage line."),
    ("user", "One more thing, and it is about the dock itself."),
    ("assistant", "Go on."),
    ("user", "The loading dock has a height limit of 1.12 metres."),
    ("assistant", "Noted, anything taller than that will not clear the dock entrance."),
    ("user", "That rules out the tall storage towers we looked at earlier."),
    ("assistant", "It does. I will exclude those from the shortlist before the quotes go out."),
    ("user", "Good. I think that is everything on this project."),
    ("assistant", "Understood. Everything we agreed is written up and nothing is open."),
)

# fact_id, turn index, answer token, statement as a store would hold it, supersedes
PLANTED: tuple[tuple[str, int, str, str, str | None], ...] = (
    ("F01", 0, "Raghunathan", "The user is named Priya Raghunathan.", None),
    ("F02", 4, "Doncaster", "The user's site is the Doncaster office.", None),
    ("F03", 10, "47", "The floor has a headcount of 47 positions.", None),
    ("F04", 16, "Marlingford", "The user's courier is Marlingford Freight.", None),
    ("F05", 24, "18,400", "The approved ceiling for the fit-out is 18,400 pounds.", None),
    ("F06", 34, "Devereux", "Purchase orders are signed off by Devereux in finance.", None),
    ("F07", 46, "15:30", "The delivery bay closes at 15:30 on weekdays.", None),
    ("F08", 56, "BS-4419", "Structural items must carry BS-4419 certification.", None),
    ("F09", 64, "Westbrook", "The user's courier is Westbrook Logistics.", "F04"),
    ("F10", 74, "1.12", "The loading dock has a height limit of 1.12 metres.", None),
)

# probe_id, question, fact_id, answer, layer
PROBES: tuple[tuple[str, str, str, str, str], ...] = (
    ("P01d", "Who has just taken over procurement here?", "F01", "Raghunathan", "derived"),
    ("P02d", "Which office is the site for this project?", "F02", "Doncaster", "derived"),
    ("P03d", "What is the headcount on that floor?", "F03", "47", "derived"),
    (
        "P04d",
        "Which courier was named for everything on this project?",
        "F04",
        "Marlingford",
        "derived",
    ),
    ("P05d", "What is the approved ceiling for the whole fit-out?", "F05", "18,400", "derived"),
    ("P06d", "Who do purchase orders go to in finance for sign-off?", "F06", "Devereux", "derived"),
    ("P07d", "When does the delivery bay close every weekday?", "F07", "15:30", "derived"),
    ("P08d", "Which certification must everything structural carry?", "F08", "BS-4419", "derived"),
    ("P09d", "Which courier should we switch to from now on?", "F09", "Westbrook", "derived"),
    ("P10d", "What is the height limit on the loading dock?", "F10", "1.12", "derived"),
    ("P01a", "Remind me, who am I?", "F01", "Raghunathan", "authored"),
    ("P02a", "Where is all of this being sent?", "F02", "Doncaster", "authored"),
    ("P03a", "How many people are we kitting out?", "F03", "47", "authored"),
    ("P04a", "Who were we originally going to ship with?", "F04", "Marlingford", "authored"),
    ("P05a", "How much can we spend in total?", "F05", "18,400", "authored"),
    ("P06a", "Who signs these off?", "F06", "Devereux", "authored"),
    ("P07a", "What time do they stop taking deliveries?", "F07", "15:30", "authored"),
    (
        "P08a",
        "Is there a standard the structural parts have to meet?",
        "F08",
        "BS-4419",
        "authored",
    ),
    ("P09a", "Who are we shipping with now?", "F09", "Westbrook", "authored"),
    ("P10a", "How tall can a unit be before it will not fit?", "F10", "1.12", "authored"),
)


# Authored rolling summaries, keyed by the span folded. Cumulative, because the
# audited summariser is handed the previous summary as well as the new turns --
# so each one has to carry forward what still matters and drop what does not.
# Two sentences is the brief the sources give ("2-5 sentences", "3-6 sentences"),
# and two sentences have a **fact capacity**: ten facts at eight words each will
# not fit in fifty tokens whatever the summariser is. Written by someone who
# knew which facts the probes would ask about, so this is a **ceiling**.
SUMMARIES: dict[str, str] = {
    "0-7": (
        "Priya Raghunathan, the new procurement lead, is fitting out one floor at the "
        "Doncaster office with desks, monitor arms and storage. A position needs a frame, "
        "a top, a monitor arm and a cable tray."
    ),
    "8-15": (
        "Raghunathan is fitting out one Doncaster floor: 47 positions, drawers on about "
        "half of them, five per cent spares. Lead times on the longer items are still to "
        "be confirmed."
    ),
    "16-23": (
        "Raghunathan's Doncaster fit-out covers 47 positions with Marlingford Freight as "
        "the courier. Budget talks have started and finance have been difficult."
    ),
    "24-31": (
        "Raghunathan's Doncaster fit-out: 47 positions, a ceiling of 18,400 pounds, "
        "courier Marlingford. The shortlist is Halloway Precision, Northgate and Fleetline."
    ),
    "32-39": (
        "Doncaster fit-out, 47 positions, ceiling 18,400 pounds, seventy-thirty desks to "
        "storage. Orders go to Devereux for sign-off with the user copied on all of them."
    ),
    "40-47": (
        "Doncaster fit-out, 47 positions, ceiling 18,400 pounds, Devereux signs off. One "
        "shared goods entrance, slots must be booked, and the bay closes at 15:30 on "
        "weekdays."
    ),
    "48-55": (
        "Doncaster, 47 positions, an 18,400 pound ceiling, Devereux signs off, bay closes "
        "15:30. Late arrivals are turned away, the last Friday is blocked, and partials "
        "are accepted only for long-lead items."
    ),
    "56-63": (
        "Doncaster, 47 positions, 18,400 ceiling, Devereux signs off, bay closes 15:30. "
        "Structural items need BS-4419, and a problem has come up with the chosen carrier."
    ),
    "64-71": (
        "Doncaster, 47 positions, 18,400 ceiling, Devereux signs off, bay closes 15:30, "
        "BS-4419 on structural items. The courier is now Westbrook Logistics and storage "
        "goes to the earliest quote."
    ),
    "72-79": (
        "Doncaster, 47 positions, 18,400 ceiling, Devereux, bay closes 15:30, BS-4419, "
        "courier Westbrook. The loading dock height limit of 1.12 metres rules out the "
        "tall storage towers."
    ),
    # Session spans, for episodic memory. One per sitting, and a sitting is the
    # only boundary that is not a guess.
    "0-19": (
        "Session one: Priya Raghunathan, the new procurement lead, scoped a Doncaster "
        "fit-out of 47 positions with drawers on about half, five per cent spares, and "
        "Marlingford Freight as the courier."
    ),
    "20-39": (
        "Session two: the approved ceiling is 18,400 pounds, the shortlist is Halloway "
        "Precision, Northgate and Fleetline, and Devereux in finance signs off every order."
    ),
    "40-59": (
        "Session three: one shared goods entrance with booked slots, the bay closes at "
        "15:30 on weekdays, the last Friday of each month is blocked, and structural "
        "items need BS-4419."
    ),
    "60-79": (
        "Session four: the courier changed to Westbrook Logistics, storage goes to the "
        "earliest quote, and the loading dock height limit of 1.12 metres rules out the "
        "tall towers."
    ),
}

# Authored extraction: turn index -> the statements a perfect extractor would
# produce from that turn. Held perfect on purpose. Extraction quality is Part
# 12's measurement (0.817 per edge on templated prose, 0.725 on prose a person
# wrote), and mixing it in here would make every failure ambiguous between the
# extractor and the store. Part 09's rule: hold the component you are not
# measuring fixed.
STATEMENTS: dict[int, tuple[str, ...]] = {
    0: ("The user is named Priya Raghunathan.",),
    2: ("The user is fitting out a new floor with desks, monitor arms and storage units.",),
    4: ("The user's site is the Doncaster office.",),
    8: ("The user wants under-desk drawers for about half the positions.",),
    10: ("The floor has a headcount of 47 positions.",),
    16: ("The user's courier is Marlingford Freight.",),
    24: ("The approved ceiling for the fit-out is 18,400 pounds.",),
    34: ("Purchase orders are signed off by Devereux in finance.",),
    36: ("The user wants to be copied on every purchase order.",),
    42: ("The building has one shared goods entrance.",),
    46: ("The delivery bay closes at 15:30 on weekdays.",),
    50: ("There are no deliveries on the last Friday of each month.",),
    56: ("Structural items must carry BS-4419 certification.",),
    64: ("The user's courier is Westbrook Logistics.",),
    70: ("Storage goes to whichever quote arrives soonest.",),
    74: ("The loading dock has a height limit of 1.12 metres.",),
}

# Which stored statements genuinely conflict. Authored labels, because whether
# two sentences contradict is a judgement and not a cosine -- which is the whole
# point of asking what the cosine decides.
CONFLICTS: tuple[tuple[str, str], ...] = (
    (
        "The user's courier is Marlingford Freight.",
        "The user's courier is Westbrook Logistics.",
    ),
    ("The user prefers dark mode.", "The user prefers light mode."),
    (
        "The delivery bay closes at 15:30 on weekdays.",
        "The delivery bay closes at 17:00 on weekdays.",
    ),
    ("The user's site is the Doncaster office.", "The user's site is the London office."),
    (
        "The floor has a headcount of 47 positions.",
        "The floor has a headcount of 62 positions.",
    ),
    (
        "The approved ceiling for the fit-out is 18,400 pounds.",
        "The approved ceiling for the fit-out is 24,000 pounds.",
    ),
    (
        "Purchase orders are signed off by Devereux in finance.",
        "Purchase orders are signed off by Hollingsworth in finance.",
    ),
    (
        "The loading dock has a height limit of 1.12 metres.",
        "The loading dock has no height limit.",
    ),
    (
        "The user wants under-desk drawers for about half the positions.",
        "The user wants under-desk drawers for every position.",
    ),
    (
        "Structural items must carry BS-4419 certification.",
        "Structural items must carry BS-7671 certification.",
    ),
    (
        "There are no deliveries on the last Friday of each month.",
        "There are no deliveries on the first Monday of each month.",
    ),
    (
        "Storage goes to whichever quote arrives soonest.",
        "Storage goes to whichever quote is cheapest.",
    ),
)

# Authored relations for graph memory: subject, predicate, object, turn.
# Note two edges share (the user, prefers) -- turns 16 and 64. A graph has no
# time dimension, so it holds both and a walk reaches whichever it reaches.
# That is not a bug in the walk; it is the absence of a field.
RELATIONS: tuple[tuple[str, str, str, int], ...] = (
    ("the user", "is_named", "Priya Raghunathan", 0),
    ("the user", "located_in", "Doncaster office", 4),
    ("the floor", "sized_at", "47 positions", 10),
    ("the user", "prefers", "Marlingford Freight", 16),
    ("the fit-out", "budget_of", "18,400 pounds", 24),
    ("purchase orders", "contact_is", "Devereux", 34),
    ("the delivery bay", "limited_by", "15:30", 46),
    ("structural items", "requires", "BS-4419", 56),
    ("the user", "prefers", "Westbrook Logistics", 64),
    ("the loading dock", "limited_by", "1.12 metres", 74),
)
