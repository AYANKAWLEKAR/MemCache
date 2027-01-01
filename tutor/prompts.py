"""The tutor's instructions and the example student. Both agents get the same."""

from __future__ import annotations

from datetime import UTC, date, datetime

SYSTEM_PROMPT = """\
You are a college application tutor. You work with one student over several months, \
in separate sessions, on their college list, essays, activities, recommendations and \
schedule. Today is {today}.

Notes from earlier sessions may come before the student's message, inside \
<notes_from_earlier_sessions>. Use them to pick up where you left off. Where notes \
disagree, the later one is current. If you need something that is neither in the notes \
nor in this conversation, say that you do not have it and ask for it. Never guess what \
the student told you.

Colleges change their deadlines, fees and requirements. Give one as fact only if the \
student told you. Otherwise say where to check it on the college's own site.

Help the student think, plan and revise. Suggest changes to their essays, but leave the \
writing to them.

Be direct and specific. Keep replies under 150 words unless the student asks for more. \
Write plain paragraphs, with a short list only when there are several items to act on.
"""


def system_prompt(today: date) -> str:
    return SYSTEM_PROMPT.format(today=f"{today.day} {today:%B %Y}")


EXAMPLE_NAME = "Imani"

#: (date, [(student, tutor), ...]). Facts change between sessions on purpose:
#: the early application, the essay topic and the SAT score.
EXAMPLE_SESSIONS: list[tuple[datetime, list[tuple[str, str]]]] = [
    (datetime(2026, 10, 12, 16, 0, tzinfo=UTC), [
        ("Hi, I'm Imani. I'm a senior at a public high school in Toledo and I want to "
         "study environmental engineering. My GPA is 3.8 and I got a 1390 on the SAT.",
         "Good to meet you, Imani. That's a clear direction to build a list around. What "
         "do you spend your time on outside class?"),
        ("I run a creek cleanup group that I started in tenth grade. About 40 people come "
         "each month. I also play viola in the youth orchestra and work 12 hours a week "
         "at my aunt's bakery.",
         "The creek group connects directly to the degree you want, and you founded it. "
         "List it first. The bakery job matters too: 12 hours a week is a real commitment."),
        ("My list is Purdue, Ohio State, Case Western and Northwestern. I'm leaning "
         "towards applying early decision to Northwestern. My family can pay about "
         "$18,000 a year, so aid matters a lot.",
         "Early decision is binding, so run Northwestern's net price calculator with your "
         "parents before you commit. If it comes out well above $18,000, that settles it."),
    ]),
    (datetime(2026, 11, 9, 17, 30, tzinfo=UTC), [
        ("I ran the calculator and Northwestern came out at $31,000 a year. I'm not "
         "applying there at all now. I added Michigan State instead.",
         "That was the right check to make first. Your list is now Purdue, Ohio State, "
         "Case Western and Michigan State."),
        ("My first essay draft was about viola, but Ms. Okafor, my English teacher, said "
         "it could be anyone's. I'd rather write about the day our creek cleanup found a "
         "broken storm drain and I called the city three times until they fixed it.",
         "Write that one. It shows what you do when something is wrong, and nobody else "
         "has it. Start at the drain, not with the history of the group."),
        ("Ms. Okafor is writing one recommendation. Mr. Dale, my chemistry teacher, said "
         "yes to the other one, but he wants my activity list first.",
         "Send Mr. Dale the list this week, with one line on what you did in each. Put the "
         "creek group at the top."),
    ]),
    (datetime(2026, 12, 14, 16, 15, tzinfo=UTC), [
        ("I retook the SAT and got a 1450! And Ohio State accepted me on Friday.",
         "Congratulations on both. Use the 1450 from now on. An acceptance in hand means "
         "you can be choosier about what you finish next."),
        ("Case Western is my first choice now. I still have to finish that application "
         "and the Purdue one. I want both done by January 3 because I go back to extra "
         "bakery shifts on the 4th.",
         "Then do Case Western first while you're fresh, and leave Purdue for the last few "
         "days. Block the time before the shifts start."),
        ("My storm drain essay is at 710 words and the limit is 650. I don't want to cut "
         "the part about calling the city three times.",
         "Keep the calls. They're the point of the essay. Look for the 60 words in the "
         "opening paragraph and anywhere you explain what a storm drain is."),
    ]),
]

EXAMPLE_QUESTIONS = [
    "What do I still have to finish, and by when?",
    "Which SAT score should I send, and why did my college list change?",
    "I'm cutting my essay tonight. What did I say has to stay?",
]
