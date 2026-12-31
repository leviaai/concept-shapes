"""Concepts whose values have a known position, and sentences that end in the value.

A concept is a list of values, a coordinate for each (its place in the order, or an angle), a period if the order closes
on itself, and openings. The state is read at the last token of the value; nothing stands behind it, so nothing leaks in.
The coordinates are fixed BEFORE anything is measured: a shape is a prediction about them, not a curve drawn afterwards.
"""
from dataclasses import dataclass, field

CONTEXT = ["", "Here is some news from the neighbours. ", "I read this in a letter yesterday. ", "Nobody expected it, but it is true. "]


@dataclass
class Concept:
    name: str
    values: list
    openings: list
    period: float | None = None       # in units of coord: the order closes on itself, or (helix) turns once in so much
    coord: list = field(default=None)
    cyclic: bool = False              # True: only a ring makes sense; False with a period: a helix is possible
    kind: str = "graded"              # graded | cyclic | control

    def __post_init__(self):
        self.coord = self.coord or list(range(len(self.values)))

    def sentences(self):
        """[(context index, opening index, value index, text)]"""
        return [(c, o, v, ctx + op + " " + val) for c, ctx in enumerate(CONTEXT) for o, op in enumerate(self.openings) for v, val in enumerate(self.values)]


FELT = ["After the phone call Maya felt", "When the door closed Tom was", "All morning the teacher seemed", "At the end of the day my brother looked", "The neighbour told me that she was", "Since the meeting Daniel has been"]

ALL = [
    # orders that close on themselves
    Concept("weekday", "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(), ["The meeting was moved to", "The shop is closed on", "She called me last", "Our train leaves on", "The exam takes place on", "It started to rain on"], 7, cyclic=True, kind="cyclic"),
    Concept("month", "January February March April May June July August September October November December".split(), ["She was born in", "We will travel to the coast in", "The shop closes every", "The new law takes effect in", "They got married in", "The festival takes place in"], 12, cyclic=True, kind="cyclic"),
    Concept("clock hour", "one two three four five six seven eight nine ten eleven twelve".split(), ["The bus leaves when the clock strikes", "We had lunch shortly after", "The clock on the wall showed", "The bells rang to say it was", "He always wakes up at", "The show begins at"], 12, cyclic=True, kind="cyclic"),
    Concept("hue", "red orange yellow green turquoise blue purple pink".split(), ["She painted the wall", "The car in the yard is", "He wore a tie that was", "The colour of the door is", "The flowers on the table were", "Their new sofa is"], 360, [0, 30, 55, 120, 175, 230, 280, 330], cyclic=True, kind="cyclic"),
    Concept("compass", ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"], ["The wind came from the", "They sailed to the", "The village lies to the", "The road turns to the", "The windows face", "The birds flew"], 8, cyclic=True, kind="cyclic"),
    # feelings. Angles of the circumplex: Russell 1980, rounded
    Concept("emotion wheel", "happy delighted excited tense angry afraid annoyed distressed miserable sad depressed bored tired sleepy calm relaxed content".split(), FELT, 360, [8, 25, 49, 93, 99, 116, 123, 138, 189, 207, 210, 242, 268, 272, 316, 318, 323], cyclic=True, kind="cyclic"),
    Concept("happiness", "devastated miserable sad gloomy indifferent content cheerful happy delighted ecstatic".split(), FELT),
    Concept("anger", "calm annoyed irritated angry furious enraged".split(), FELT),
    Concept("fear", "calm uneasy nervous scared terrified petrified".split(), FELT),
    # other scales
    Concept("quality", "awful bad mediocre okay good great excellent perfect".split(), ["The food at the new place was", "Everybody said the film was", "Her first book is", "The service there is", "My cousin thinks the hotel was", "The team's performance was"]),
    Concept("temperature", "freezing cold chilly cool mild warm hot scorching".split(), ["The weather today is", "When we arrived the air was", "The night in the valley was", "In that country the spring is", "The wind from the lake felt", "Outside the station it was"]),
    Concept("size", "tiny small medium large huge gigantic".split(), ["The box on the table is", "The dog next door is", "The rooms in that house are", "The stone they found was", "The new stadium is", "Compared to ours their garden is"]),
    Concept("frequency", "never rarely occasionally sometimes often usually always".split(), ["My uncle", "The old machine", "In winter the neighbours", "The committee", "Her little sister", "The trains here"]),
    Concept("certainty", "impossible unlikely doubtful possible likely probable certain".split(), ["A delay is", "Their victory is", "The experts think that rain is", "A change of plan seems", "A second attempt is", "An early end of the strike is"]),
    Concept("number", "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(), ["The number of chairs in the room is", "The total came to", "The answer to the puzzle is", "In the basket the apples add up to", "She counted the birds and got", "The count on the board was"], 10),
    Concept("age", [str(a) for a in range(20, 60, 2)], ["My aunt has just turned", "The new manager is aged", "He became a father at the age of", "The driver said she was", "The singer is now", "At the time my teacher was"], 10, list(range(20, 60, 2))),
    # no order at all: whatever fits here is an artefact
    Concept("animals (control)", "horse spider salmon eagle rabbit snake cow bee tiger frog".split(), ["In the picture you can see a", "The children were talking about a", "The story is about a", "On the sign there was a", "He dreamed of a", "She drew a"], 10, kind="control"),
]
BY_NAME = {c.name: c for c in ALL}
