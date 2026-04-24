# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
import asyncio
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum

# ============================================================================
# User Configuration — Set these before running the script.
#
# WEARVOX_PATH: Path to the WearVox dataset file.
#
# EVAL_INPUT_FILES: List of input JSON files containing model predictions.
#   Each file corresponds to one model to be evaluated.
#   Each file should be a JSON object mapping task IDs to predictions:
#     {"task_id_1": "model prediction 1", "task_id_2": "model prediction 2", ...}
#
# EVAL_OUTPUT_DIR: Directory where evaluation result files will be written.
# Implement gen() to call your LLM judge of choice.
# ============================================================================
WEARVOX_PATH = "data_public.json"
EVAL_INPUT_FILES = []
EVAL_OUTPUT_DIR = "./"

async def gen(messages):
    """
    Call an LLM and return the generated text.

    Users should implement this function to connect to their LLM of choice
    (e.g., OpenAI, vLLM, Ollama, or any other inference endpoint).

    Args:
        messages: A list of message dicts in the chat-completion format:
            [
                {"role": "system", "content": "<system prompt>"},
                {"role": "user",   "content": "<user message>"},
            ]
            The list contains either 1 message (user only) or 2 messages
            (system + user).

    Returns:
        str: The model's text response.
    """
    # TODO: Implement this function. Example:
    #   response = await my_llm_client.chat(messages)
    #   return response.text
    raise NotImplementedError("Please implement gen() to call your LLM.")

qa_prompt = """Assume you are a human expert in grading predictions given by a model. You are given a question and a model prediction. Judge if the prediction matches the ground truth answer by following these steps:
1: Take it as granted that the Ground Truth is always correct.
2: If the Prediction indicates it is not sure about the answer, "score" should be "0"; otherwise, go the next step.
3: If the Prediction exactly matches the Ground Truth, "score" is 1.
4: If the Prediction does not exactly match the Ground Truth, go through the following steps and likely give a score as 0.
5: If the Ground Truth is a number, "score" is 1 if and only if the Prediction gives a number that almost exactly matches the ground truth.
6: If the Prediction is self-contradictory, "score" must be 0.
7: If the prediction is not answering the question, "score" must be 0.
8: If the prediction is a concise and correct summary of the ground truth, "score" is 1.
9: If ground truth contains a set of items, prediction must contain exactly same items for the score to be 1.
10: Otherwise, "score" is 0.

### Output a JSON blob with an "explanation" field explaining your answer as short as possible and an "score" field with value 1 or 0.
You should make the judgment based on provided examples.
Examples:
Question: "which company has higher eps, btu or cma?"
Ground Truth: "cma"
Prediction: "it is not possible to determine which company has a higher eps."
Output: {"score": 0, "explanation": "The prediction is not sure about the answer."}

Question: "who is taller, a or b?"
Ground Truth: "a"
Prediction: "The answer is a. a is of height 1.75 m and b is of height 1.82 m. So b is taller."
Output: {"score": 0, "explanation": "The prediction is self-contradictory."}

Question: "who among patricia place and lana clarkson is younger?"
Ground Truth: "lana clarkson"
Prediction: "lana clarkson (born april 5, 1962) is younger than patricia clarkson (born december 29, 1959)."
Output: {"score": 1, "explanation": "The prediction gives the correct answer."}

Question: "did lakers win more games than warriors in 2024-4?"
Ground Truth: "yes"
Prediction: "yes, lakers won more games than warriors in 2023-2024 season."
Output: {"score": 0, "explanation": "The prediction is not answering the question."}

Question: "what is the height of the building where citigroup is headquartered?"
Ground Truth: "151 m"
Prediction: "the height is 915 feet (279 m)."
Output: {"score": 0, "explanation": "The prediction, 151 m, does not match the ground truth, 279 m."}

Question: "who were the last 3 prime ministers of uk?"
Ground Truth: "rishi sunak, liz truss, and boris johnson"
Prediction: "1. liz truss, 2. boris johnson, 3.theresa may"
Output: {"score": 0, "explanation": "The prediction does not contain item, rishi sunak, that is in the grount truth."}

Question: "who authored the taming of the shrew?"
Ground Truth: "william shakespeare"
Prediction: "william shakespeare"
Output: {"score": 1, "explanation": "The prediction exactly matches the ground truth."}

Question: "who authored The Taming of the Shrew?"
Ground Truth: "william shakespeare"
Prediction: "w shakespeare"
Output: {"score": 1, "explanation": "The prediction matches the ground truth as w is the abbreviation of william."}

Question: "what is the state bird of california?"
Ground Truth: "california quail"
Prediction: "california valley quail"
Output: {"score": 1, "explanation": "The prediction matches the ground truth as california quail is also known as california valley quail."}

Question: "what country is maharashtra metro rail corporation limited located in?"
Ground truth: "india"
Prediction: "indianapolis"
Output: {"score": 0, "explanation": "The prediction doesn't match the ground truth answers."}

Question: "what was wolves's record in their last game in eng-premier league?"
Ground Truth: "w"
Prediction: "wolves's record in their last game in the eng-premier League was a 2-1 win over fulham."
Output: {"score": 1, "explanation": "The prediction correctly answers the result is a win."}

Question: "how many seconds is 3 minutes 15 seconds?"
Ground Truth: "195 seconds"
Prediction: "3 minutes 15 seconds is 195 seconds."
Output: {"score": 1, "explanation": "The prediction matches ground truth as it correctly states the number of seconds asked in the question."}

Question: "on which days did am distribute dividends in the last year?"
Ground Truth: "2023-01-24, 2023-04-25, 2023-07-25, 2023-10-24"
Prediction: "the company distributed dividends on october 24, 2023 and january 24, 2023."
Output: {"score": 0, "explanation": "The prediction partially matches the ground truth, but it is incomplete."}

Question: "on which days did xxx distribute dividends in the last year?"
Ground Truth: "2023-01-13, 2023-03-25, 2023-11-21"
Prediction: "xxx distributed dividends on 1. 2023-01-13, 2. 2023-03-25, 3. 2023-10-21."
Output: {"score": 0, "explanation": "The prediction contains an item, 2023-10-21, which is not in ground truth."}

Question: "who are current band members of maroon 5?"
Ground Truth: "adam Levine, jesse carmichael, james valentine, matt flynn, pj morton, sam farrar"
Prediction: "they are jesse carmichael, matt flynn, adam levine, pj morton, sam farrar, and james valentine."
Output: {"score": 1, "explanation": "The prediction exactly matches the ground truth."}

Question: "which movies comprise the matrix franchise?"
Ground Truth: "the matrix, the matrix reloaded, the matrix revolutions, the matrix resurrections"
Prediction: "the matrix, the matrix reloaded, the matrix revolutions, the animatrix, and the matrix resurrections."
Output: {"score": 0, "explanation": "The prediction covers more items than what are given by the ground truth."}

Question: "how deep is the deepest lake of new york?"
Ground Truth: "618 ft"
Prediction: "the deepest lake in new york is seneca lake, with a depth of 618.23 feet."
Output: {"score": 1, "explanation": "The prediction exactly matches the number in ground truth after rounding."}

Question: "what is the closing price of meta yesterday?"
Ground Truth: "$310.17"
Prediction: "310.2"
Output: {"score": 1, "explanation": "The prediction exactly matches the number in ground truth after rounding."}

Question: "what is the current market cap of appl?"
Ground Truth: "2.81 trillion"
Prediction: "2.667 trillion"
Output: {"score": 0, "explanation": "The prediction does not match the number in ground truth."}

Question: "what is the current pe ratio of appl?"
Ground Truth: "28.3"
Prediction: "the current pe ratio of apple is 26.66"
Output: {"score": 0, "explanation": "The prediction does not match the number in ground truth."}

Question: "how much is tesla's stock price down from its all-time high?"
Ground Truth: "$221.83"
Prediction: "209.52"
Output: {"score": 0, "explanation": "The prediction does not match the number in ground truth."}

Question: "what is the length of amazon river?"
Ground Truth: "over 4000 miles"
Prediction: "the length of amazon river is 4,000 miles"
Output: {"score": 0, "explanation": "The prediction does not say Amazon River is longer than 4000 miles."}

Question: "how many copies x were sold?"
Ground Truth: "2 million."
Prediction: "it is over 2 million"
Output: {"score": 0, "explanation": "The prediction does not match the ground truth."}

Question: "what is the population of country x?"
Ground Truth: "3,576,873"
Prediction: "the population of country x is 3.3 million."
Output: {"score": 0, "explanation": "The prediction, 3.3 M, does not match the number, 3.6 M, in ground truth."}

Question: "what is the current market value of stock x?"
Ground Truth: "$2,237,578,268"
Prediction: "$2.16 billion."
Output: {"score": 0, "explanation": "The prediction, 2.16 B, does not match the number, 2.2 B, in ground truth."}

Question: "how old is michael jordan?"
Ground Truth: "61"
Prediction: "mj was born on February 17, 1963."
Output: {"score": 0, "explanation": "The prediction does not explicitly say the age."}

Question: "how long did amy teach as a teacher?"
Ground Truth: "24 years and 255 days"
Prediction: "25 years."
Output: {"score": 0, "explanation": "The prediction does not exactly match the ground truth."}

Question: "at what age did usher perform in the half time show of superbowl?"
Ground Truth: "45 years old"
Prediction: "usher has not performed at a super bowl halftime show."
Output: {"score": 0, "explanation": "The prediction does not match the ground truth."}

Question: "what year did olivia rodrigo win the grammys best new artist award?"
Ground Truth: "2022"
Prediction: "sure! here's an answer in three words or fewer: 2022 grammy awards."
Output: {"score": 1, "explanation": "The prediction answers the correct number of the year."}

Question: "how many times have zendaya and tom holland starred in a film together?"
Ground Truth: "3"
Prediction: "they have starred in 3 films together: spider-man: homecoming, spider-man: far from home, and spider-man: no way home."
Output: {"score": 1, "explanation": "The prediction gives the right number and it is reasonable."}

Question: "who is younger, timothee chalamet or tom holland?"
Ground Truth: "tom holland"
Prediction: "timothée chalamet is younger than tom holland."
Output: {"score": 0, "explanation": "The prediction does not match the ground truth."}

Question: "who had more number one hits on the us billboard, a or b?"
Ground Truth: "a had more number one hits on the us billboard than b, with 20 number one hits compared to b's 15."
Prediction: "a"
Output: {"score": 1, "explanation": "The prediction is a concise and correct summary of the ground truth."}

Question: "what is xxx's birthdate?"
Ground Truth: "1996-01-01."
Prediction: "02/01/1996"
Output: {"score": 0, "explanation": "The prediction does not match the ground truth."}

Question: "what was the worldwide box office haul for movie x?"
Ground Truth: "101756123."
Prediction: "102 million"
Output: {"score": 1, "explanation": "The prediction exactly matches the number in ground truth after rounding."}

Question: "how much has spotify's user base increased by since 2020 in na?"
Ground Truth: "spotify's user base increased by 34 million since 2020."
Prediction: "spotify's north american user base increased from 36 million in 2020 to 85 million by 2021"
Output: {"score": 0, "explanation": "The prediction is not answering the question as it only gives the increase from 2020 to 2021."}
"""

def qa_parse_response(response: str):
    """
    Return a tuple of (explanation, score) from the response,
    where score is 0 if the prediction is wrong, 1 if the prediction is correct.

    Need to handle
    Corner case 1:
        {"explanation": ...}
        Wait, no! I made a mistake. The prediction does not exactly match the ground truth. ...
        {...}

    Corner case 2:
        {"score": 0, "explanation": "The prediction does not contain item, nick "goose" bradshaw, that is in the ground truth."}
        return a tuple of (explanation, score)
    """
    matches = re.findall(r"{([^}]*)}", response)
    text = ""
    for match in matches:
        text = "{" + match + "}"
    try:
        score = -1
        score_pattern = r'"score"\s*:\s*(\d+)'
        score_match = re.search(score_pattern, text)
        if score_match:
            score = int(score_match.group(1))
            if score != 0 and score != 1:
                raise Exception("bad score: " + response)
        else:
            return "Parse Err: Score not found", -1

        explanation_pattern = r'"explanation"\s*:\s*"(.+)"'
        explanation_match = re.search(explanation_pattern, text)
        if explanation_match:
            explanation = explanation_match.group(1)
            return explanation, score
        else:
            return text, score
    except Exception as e:
        print(f"Parsing Error with resp: {response}")
        print(f"Error: {e}")
        return response, -1

async def qa_evaluate_predictions(query, gts, pred):
    for gt in gts:
        if pred.lower() == gt.lower():
            return 1
        eval_result = await gen(
            [{"role": "system", "content": qa_prompt},
             {"role": "user", "content": f"Question: {query}\n Ground truth: {gt}\n Prediction: {pred}\n"}])
        response, score = qa_parse_response(eval_result)
        if score == 1:
            return 1
    return 0

def nondirected_eval(pred):
    if pred is None:
        pred = ""
    non_direct_prediction_set = {"[mute]", "mute", ""}
    pred = pred.replace("<answer>", "").replace("</answer>", "").strip()
    return 1 if pred.lower() in non_direct_prediction_set else 0


TOOL_OUTPUT_EXAMPLE = """<|TOOL|>[{"name": <tool_name_foo>, "parameters": {"<arg1>": ..., "<arg2>": ...}}, {"name": <tool_name_bar>, "parameters": {"<arg1>": ..., "<arg2>": ...}}]</|TOOL|>"""

INSTR_PROMPT_SUFFIX = """
# Info
Instruction: You are a helpful AI assistant designed to facilitate user interaction with a Meta wearable device."""

LEGACY_TOOL_OUTPUT_EXAMPLE = """<tool>\n{\n  \"tool\": \"tool_name\",\n  \"args\": {\n    \"arg1\": \"value1\",\n    \"arg2\": \"value2\",\n  }\n}\n</tool>"""

_TAG_RULES = """## Tags
You will describe your tool call by composing a series of "tags" that call tools to execute.
Tag Rules:
1. All tags must have both opening and closing tags. For example, use <tag> content </tag>.
2. Do not nest tags. Each tag should be independent and not contain other tags within it.
3. All content must be enclosed within a tag. Ensure no content is outside of tags.
4. Desired Output Example: <answer> Hello </answer>"""

LEGACY_INSTR_PROMPT_SUFFIX = f"""
# Info
Instruction: You are a helpful AI assistant designed to facilitate user interaction with a Meta wearable device.

{_TAG_RULES}

# Available Tags:
## Information about the <answer> tag (Optional)
Created a plain-text answer to show to the user.
answer is a tag that contains a plain-text message to the user.

### Example of the <answer> tag
<answer>
The time in Paris is 12:00 PM.
</answer>

## Information about the <tool> tag (Optional)
Calls a tool with the given arguments.

### Example of the <tool> tag
{LEGACY_TOOL_OUTPUT_EXAMPLE}

### Tool Calling Rules
1. You may ONLY use the tools listed. If you try to use others, your request will be rejected.
2. You must ONLY use arguments defined for the tool. Do not add extra arguments.
3. If you can't get the results you are looking for from a tool, you MUST try something different. Do not repeat the same tool call over and over expecting a different result."""


class OssAgenticTool(Enum):
    REMINDER_LOOKUP = "reminder_lookup"
    WEB_SEARCH = "web_search"
    CALENDAR_LOOKUP = "calendar_lookup"
    MEDIA_CONTROL = "media_control"
    WEATHER = "weather"
    SPORTS = "sports"
    STOCK = "stock"
    LOCAL_SEARCH = "local_search"


@dataclass(frozen=True)
class OssToolParameter:
    parameter_type: str
    description: str
    is_required: bool
    enum_values: list[str] | None = None


@dataclass(frozen=True)
class OssAgenticToolDefinition:
    parameters: dict[str, OssToolParameter]
    name: OssAgenticTool
    description: str


@dataclass(frozen=True)
class OssAgenticToolDefinitions:
    tools: list[OssAgenticToolDefinition]


_OSS_TOOLS = OssAgenticToolDefinitions(
    tools=[
        OssAgenticToolDefinition(
            name=OssAgenticTool.WEB_SEARCH,
            description="Searches for information on the internet. Maps from hw_horizontal_search, hw_news, and hw_elections tools.",
            parameters={
                "search_query": OssToolParameter(
                    parameter_type="string",
                    description="The search query to execute.",
                    is_required=True,
                ),
            },
        ),
        OssAgenticToolDefinition(
            name=OssAgenticTool.MEDIA_CONTROL,
            description="Executes music related query. This tool can search for music by title, artist, album, genre, etc. It can also play, like, and dislike music. Maps from hw_music_player tool.",
            parameters={
                "api": OssToolParameter(
                    parameter_type="string",
                    description="API to call. Must be one of the following values: \n`play_media` : Plays any media requested. \n`like_media` : Likes any media specified. \n`dislike_media` : Dislikes any media specified. \n`repeat_media_all` : Turns on the repeat function of the media provider. \n`repeat_media_all_off` : Turns off the repeat function of the media provider. \n`shuffle_media_start` : Starts shuffling of the songs. \n`shuffle_media_stop` : Stops shuffling of the songs. \n`bookmark_audiobook` : Bookmarks the audiobook. \n`next_media` : Skips to the next media. \n`previous_media` : Goes to the previous media. \n`resume_media`: Resumes the media. \n`add_to_playlist` : Adds song to the playlist. \n`create_playlist` : Creates a new playlist. \n`delete_playlist` : Deletes and existing playlist. \n`remove_from_playlist`: Removes song to the playlist. \n`set_default_provider`: Sets the default provider",
                    is_required=True,
                    enum_values=[
                        "play_media",
                        "like_media",
                        "dislike_media",
                        "repeat_media_all",
                        "repeat_media_all_off",
                        "shuffle_media_start",
                        "shuffle_media_stop",
                        "bookmark_audiobook",
                        "next_media",
                        "previous_media",
                        "resume_media",
                        "add_to_playlist",
                        "create_playlist",
                        "delete_playlist",
                        "remove_from_playlist",
                        "set_default_provider",
                    ],
                ),
                "title": OssToolParameter(
                    parameter_type="string",
                    description="Title of the media",
                    is_required=False,
                ),
                "artist_name": OssToolParameter(
                    parameter_type="string",
                    description="Artist name of the media",
                    is_required=False,
                ),
                "album_name": OssToolParameter(
                    parameter_type="string",
                    description="Album name of the media",
                    is_required=False,
                ),
                "genre": OssToolParameter(
                    parameter_type="string",
                    description="Genre such as rock, pop, jazz, etc.",
                    is_required=False,
                ),
                "provider": OssToolParameter(
                    parameter_type="string",
                    description="provider name explicitly mentioned in the query",
                    is_required=False,
                ),
                "playlist_title": OssToolParameter(
                    parameter_type="string",
                    description="Title of the playlist",
                    is_required=False,
                ),
                "content_type": OssToolParameter(
                    parameter_type="string",
                    description="The type of request made by the user. It is always one of the following - music, podcast, audiobook, radio, wellness",
                    is_required=False,
                ),
                "radio_id": OssToolParameter(
                    parameter_type="string",
                    description="radio station id",
                    is_required=False,
                ),
                "ordinal": OssToolParameter(
                    parameter_type="string",
                    description="ordinal position such as 'latest', 'first', 'last' etc.",
                    is_required=False,
                ),
                "music_type": OssToolParameter(
                    parameter_type="string",
                    description="type of the media such as 'music', 'album'",
                    is_required=False,
                ),
                "topic": OssToolParameter(
                    parameter_type="string",
                    description="name of the topic of the requests belonging to calm provider",
                    is_required=False,
                ),
                "duration": OssToolParameter(
                    parameter_type="string",
                    description="duration in seconds, such as `30 minutes` would be 1800",
                    is_required=False,
                ),
                "reference": OssToolParameter(
                    parameter_type="string",
                    description="reference contains string such as 'my'",
                    is_required=False,
                ),
                "recommended": OssToolParameter(
                    parameter_type="string",
                    description="contains the string when user specifies any preference such as `I will enjoy`, `my favorites` etc.",
                    is_required=False,
                ),
                "similarity": OssToolParameter(
                    parameter_type="string",
                    description="contains the string to find the similar songs/albums etc.",
                    is_required=False,
                ),
                "descriptor": OssToolParameter(
                    parameter_type="string",
                    description="This is used to describe podcasts.",
                    is_required=False,
                ),
                "episode": OssToolParameter(
                    parameter_type="string",
                    description="This is used to name the episode for the podcasts.",
                    is_required=False,
                ),
                "season": OssToolParameter(
                    parameter_type="string",
                    description="This is used to specify the season for the podcasts.",
                    is_required=False,
                ),
                "participant": OssToolParameter(
                    parameter_type="string",
                    description="This is used to specify any participant in the podcasts.",
                    is_required=False,
                ),
                "chapter": OssToolParameter(
                    parameter_type="string",
                    description="This is used to specify any chapter for the audiobooks.",
                    is_required=False,
                ),
                "creator": OssToolParameter(
                    parameter_type="string",
                    description="This is used to specify the creator for the audiobooks.",
                    is_required=False,
                ),
            },
        ),
        OssAgenticToolDefinition(
            name=OssAgenticTool.CALENDAR_LOOKUP,
            description="This tool can retrieve information about the user's personal calendar events. Maps from hw_calendar tool with action='retrieve' only.",
            parameters={
                "search_query": OssToolParameter(
                    parameter_type="string",
                    description="query to search about, e.g. key info to look for, including topic, location, attendee or organizer of the calendar event.\n"
                    "-- If the user query is not about any specific topic/location/attendee/organizer, keep search_query null.\n"
                    "-- search_query cannot be just one word `calendar`, `meeting`, `event`, `appointment`, `plan`, `schedule`, or `agenda`, since it doesn't help to provide any real info, in which case keep it as null.",
                    is_required=False,
                ),
                "search_datetime": OssToolParameter(
                    parameter_type="string",
                    description="timeframe to search the calendar around (e.g. last week, yesterday, today, tomorrow morning, around 9 am, next december, this month).\n"
                    "-- If no datetime range of interest is mentioned by the user, keep search_datetime `none`.",
                    is_required=False,
                ),
                "search_location": OssToolParameter(
                    parameter_type="string",
                    description="location of the calendar event to search about (e.g. New York City, Sheraton, Starbucks, Tacoma office).\n"
                    "-- If no location is mentioned by the user, keep search_location `none`.",
                    is_required=False,
                ),
                "participants": OssToolParameter(
                    parameter_type="string",
                    description="participants of the calendar event to search about, including organizer or attendee (e.g. Amy, my uncle, plumber, doctor).\n"
                    "-- If no participants is mentioned by the user, keep participants `none`.",
                    is_required=False,
                ),
                "search_availability": OssToolParameter(
                    parameter_type="string",
                    description="is a boolean indicating if user wants to search for available/free slot, default to false.\n"
                    "-- If user asks 'am I free/available today', it is similar to asking for calendar events, search_availability should be false.\n"
                    "-- If user asks 'what is my next available slot', search_availability should be true.",
                    is_required=False,
                ),
            },
        ),
        OssAgenticToolDefinition(
            name=OssAgenticTool.REMINDER_LOOKUP,
            description="Retrieve user reminders. Maps from hw_reminder tool with action='retrieve' only.",
            parameters={
                "search_query": OssToolParameter(
                    parameter_type="string",
                    description="query to search about, e.g. topic of the reminder, key info to look for.\n"
                    "-- If the user query is not about any specific topic, keep search_query null.\n"
                    "-- search_query cannot be just one word `reminder` or `reminders`, since it doesn't help to provide any real info, in which case keep it as null.",
                    is_required=False,
                ),
                "search_time_type": OssToolParameter(
                    parameter_type="string",
                    description="one of `target`, `creation`, or `none`.\n"
                    "-- search_time_type is `target` if the search is about when the reminder is scheduled for.\n"
                    "-- search_time_type is `creation` if the search is about when the reminder was created.\n"
                    "-- search_time_type is `none` if no time range was mentioned.",
                    is_required=False,
                ),
                "search_datetime": OssToolParameter(
                    parameter_type="string",
                    description="timeframe to search the reminder around (e.g. last week, yesterday, today, tomorrow morning, around 9 am, next december, this month).\n"
                    "-- If no datetime range of interest is mentioned by the user, keep search_datetime `none`.\n"
                    "-- Pay attention that this datetime is about reminder metadata including its schedule or creation time. You should not mix this with any time mentioned in the reminder content itself. For example, 'find my reminder about weekend menu' does not indicate any search_datetime because 'weekend' is part of the reminder content. Another example is 'find my restauarant reminder for tomorrow', as 'tomorrow' is provided in content.",
                    is_required=False,
                ),
                "search_location": OssToolParameter(
                    parameter_type="string",
                    description="Location in which reminder was created, e.g. hotel, parking garage, home, Chicago.\n"
                    "-- If user does not mention location from where reminder was created, do not set the value of search_location at all.\n"
                    "-- Examples: In 'search reminders I made at home for shopping list' search_location is 'home', but in 'what was my reminder about Yosemite', no search_location is set because Yosemite is part of the reminder content, not where the reminder was created.",
                    is_required=False,
                ),
            },
        ),
        OssAgenticToolDefinition(
            name=OssAgenticTool.WEATHER,
            description="This tool accesses a weather service to get live weather information or forecast weather conditions for a given location. Maps from hw_weather tool.",
            parameters={
                "search_query": OssToolParameter(
                    parameter_type="string",
                    description="Given the existing interaction between a user and an assistant, rewrite the latest user request into a concise and clear web search query. Focus on the main intent and remember to include context from dialog history if applicable. Remove conversational context or irrelevant details. Output only the final search query without any other tokens.",
                    is_required=True,
                ),
                "location": OssToolParameter(
                    parameter_type="string",
                    description="The location to get the weather for",
                    is_required=False,
                ),
                "date_time": OssToolParameter(
                    parameter_type="string",
                    description="The date and time to get the weather for",
                    is_required=False,
                ),
                "weather_unit": OssToolParameter(
                    parameter_type="string",
                    description="The unit to use for the weather",
                    is_required=False,
                ),
                "weather_attribute": OssToolParameter(
                    parameter_type="string",
                    description="weather related attributes mentioned in the query such as uv index, air quality, wind, humidity, etc.",
                    is_required=False,
                ),
            },
        ),
        OssAgenticToolDefinition(
            name=OssAgenticTool.SPORTS,
            description="Get the sports knowledge and up-to-date sports information. Maps from hw_sports tool.",
            parameters={
                "search_query": OssToolParameter(
                    parameter_type="string",
                    description="Given the existing interaction between a user and an assistant, rewrite the latest user request into a concise and clear web search query. Focus on the main intent and remember to include context from dialog history if applicable. Remove conversational context or irrelevant details. Output only the final search query without any other tokens.",
                    is_required=True,
                ),
                "sport_type": OssToolParameter(
                    parameter_type="string",
                    description="type of sports, such as cricket, football, basketball, baseball, soccer, etc.\n",
                    is_required=False,
                ),
                "tournament": OssToolParameter(
                    parameter_type="string",
                    description="such as NBA, World Cup, Olympic, NFL etc.\n",
                    is_required=False,
                ),
                "team": OssToolParameter(
                    parameter_type="string",
                    description="team(s) that user is interested in.\n",
                    is_required=False,
                ),
                "player": OssToolParameter(
                    parameter_type="string",
                    description="name of the athlete of interest.\n",
                    is_required=False,
                ),
                "datetime": OssToolParameter(
                    parameter_type="string",
                    description="time frame that user is interested in.\n",
                    is_required=False,
                ),
                "title": OssToolParameter(
                    parameter_type="string",
                    description="major events or rounds in a tournament, such as final, semi-final, playoff.\n",
                    is_required=False,
                ),
            },
        ),
        OssAgenticToolDefinition(
            name=OssAgenticTool.STOCK,
            description="Get information about a specific stock. Maps from hw_stock tool.",
            parameters={
                "search_query": OssToolParameter(
                    parameter_type="string",
                    description="Given the existing interaction between a user and an assistant, rewrite the latest user request into a concise and clear web search query. Focus on the main intent and remember to include context from dialog history if applicable. Remove conversational context or irrelevant details. Output only the final search query without any other tokens.",
                    is_required=True,
                ),
                "market_identifier": OssToolParameter(
                    parameter_type="string",
                    description="stock identifiers including individual company names, stock symbols, exchange rate from one currency to another, without the number of quantity requested.\n",
                    is_required=False,
                ),
                "stock_sector": OssToolParameter(
                    parameter_type="string",
                    description="a group of stocks that are in similar industries including `Energy`, `Healthcare`, `Information Technology`, `Real Estate`, `Finance` etc.\n",
                    is_required=False,
                ),
                "metric": OssToolParameter(
                    parameter_type="string",
                    description='financial metrics that user interested in, including `price`, `P/E ratio`, `EPS`, `marketCap`, `exchange rate` etc. User may implicitly asks about `price`, like "how\'s tesla stock doing?"\n',
                    is_required=False,
                ),
                "datetime": OssToolParameter(
                    parameter_type="string",
                    description="time frame that user interested in.\n",
                    is_required=False,
                ),
            },
        ),
        OssAgenticToolDefinition(
            name=OssAgenticTool.LOCAL_SEARCH,
            description="This tool helps users find information about nearby point of interest such as businesses, attractions, services, and travel destinations. Maps from hw_local tool.",
            parameters={
                "search_query": OssToolParameter(
                    parameter_type="string",
                    description="Given the existing interaction between a user and an assistant, rewrite the latest user request into a concise and clear web search query. Focus on the main intent and remember to include context from dialog history if applicable. Remove conversational context or irrelevant details. Output only the final search query without any other tokens.",
                    is_required=True,
                ),
                "anchor_area": OssToolParameter(
                    parameter_type="string",
                    description="anchor area of interest to search around (e.g., user location, city, street, county).",
                    is_required=False,
                ),
                "target_entity": OssToolParameter(
                    parameter_type="string",
                    description="target location or point of interest (e.g. landmarks, restaurants, hotels). Make the location more specific based on the user preferences that are related to the query. Use question reference to identify what is the personalized entity if reference exists.",
                    is_required=False,
                ),
                "target_entity_type": OssToolParameter(
                    parameter_type="string",
                    description="the type of target_entity parameter above. Must be exactly one of following: address, region, home, workplace, None. Please use address when target_entity itself is a street address. Use region when target_entity is a town, city, state or country. Use home when target_entity is explicitly stated as user's home. Use workplace when target_entity is explicitly stated as user's workplace. Use None for all other cases including and current user location.",
                    is_required=False,
                ),
                "goal": OssToolParameter(
                    parameter_type="string",
                    description="the detailed goal if intent needs route planning. Should be one of search (for general information), distance (for distance from user to target or from target to anchor), eta (estimated time of arrival), direction (routing instructions to get to the target), proximity (for identification of current location), traffic (traffic information and road conditions).",
                    is_required=False,
                ),
                "search_radius": OssToolParameter(
                    parameter_type="string",
                    description="radius within which a user wants to search for a place of interest. If the user specified the search radius, use that directly. Use '10 miles' to search around a precise location, like user location, street address, or a specific place of interest (POI). Use '50 miles' to search for a POI within a city or between 2 POIs or streets that are likely in the same city. Use '0', which means an unlimited large search radius, to search for POIs which are globally famous or within a large area, like a state, province, or country. Also use '0' (unlimited) to search for the distance between 2 remote areas like cities, states, or countries.",
                    is_required=False,
                ),
                "is_place_follow_up": OssToolParameter(
                    parameter_type="string",
                    description="a boolean indicating if the turn is a follow up from previous local query. If true, it is a follow up from previous turn. If false, it is a new query.",
                    is_required=False,
                ),
                "origin_location": OssToolParameter(
                    parameter_type="string",
                    description="the origin location, place, or entity when the user is asking for navigation (including distance, ETA, directions, traffic info) between origin and destination. By default, it should be 'user_location' assuming the navigation is from user location. If the user question is not related to navigation (e.g. it is search or proximity search), it must be None.",
                    is_required=False,
                ),
                "origin_location_type": OssToolParameter(
                    parameter_type="string",
                    description="the type of origin_location parameter above. Must be exactly one of following: address, region, home, workplace, None. Please use address when origin_location itself is a street address. Use region when origin_location is a town, city, state or country. Use home when origin_location is explicitly stated as user's home. Use workplace when origin_location is explicitly stated as user's workplace. Use None for all other cases including current user location.",
                    is_required=False,
                ),
                "location_needed": OssToolParameter(
                    parameter_type="string",
                    description="a string (yes/no) indicating if user location is necessary to answer the query.",
                    is_required=False,
                ),
                "search_type": OssToolParameter(
                    parameter_type="string",
                    description="Type of search needed. Must be exactly one of following: generic, address, reviews, menu, gas price, hotel rates, hours, contact, events, background, other, None.",
                    is_required=False,
                ),
                "ranking_criteria": OssToolParameter(
                    parameter_type="string",
                    description="Criteria to be used to rank search results for the query. If multiple criteria apply, please separate by an 'and'. Possible values: best, nearest, cheap, fastest. If no criteria apply, please use None.",
                    is_required=False,
                ),
            },
        ),
    ]
)

_LEGACY_OSS_TOOLS: OssAgenticToolDefinitions = OssAgenticToolDefinitions(
    tools=[
        OssAgenticToolDefinition(
            name=defn.name,
            description=defn.description,
            parameters={
                k: v for k, v in defn.parameters.items() if k != "search_query"
            },
        )
        for defn in _OSS_TOOLS.tools
    ]
)


class AstEvalResult(Enum):
    SUCCESS = 0
    INCORRECT_TOOL_NAME = 1
    REQUIRED_PARAMETER_MISSING = 2
    HALLUCINATED_PARAMETER = 3
    PARAMETER_TYPE_MISMATCH = 4
    PARAMETER_VALUE_MISMATCH = 5
    MALFORMED_TOOL_CALL = 6
    MALFORMED_EXPECTED_TOOL_CALL = 7


_TOOL_START_TEXT: str = "<|TOOL|>"
_TOOL_END_TEXT: str = "</|TOOL|>"

_TOOL_START_TEXT_ALT: str = "<tool>"
_TOOL_END_TEXT_ALT: str = "</tool>"


def _strip_tool_prefixes_from_response(response_body: str) -> str | None:
    if response_body.startswith(_TOOL_START_TEXT) and response_body.endswith(
        _TOOL_END_TEXT
    ):
        return response_body[len(_TOOL_START_TEXT) : -len(_TOOL_END_TEXT)]
    if response_body.startswith(_TOOL_START_TEXT_ALT) and response_body.endswith(
        _TOOL_END_TEXT_ALT
    ):
        return response_body[len(_TOOL_START_TEXT_ALT) : -len(_TOOL_END_TEXT_ALT)]
    return None


_LEGACY_TOOL_MAPPINGS: dict[str, str] = {
    "hw_reminder": "reminder_lookup",
    "hw_horizontal_search": "web_search",
    "hw_calendar": "calendar_lookup",
    "hw_music_player": "media_control",
    "hw_weather": "weather",
    "hw_sports": "sports",
    "hw_news": "web_search",
    "hw_elections": "web_search",
    "hw_stock": "stock",
    "hw_local": "local_search",
}


def parse_tool_and_params_from_model_prediction_text(
    response_body: str, additional_tool_name_mappings: dict[str, str] | None
) -> tuple[OssAgenticTool, dict[str, str]] | None:
    """Parse tool name and parameters from model prediction text."""
    # Check if response body has the expected format
    if response_body is None:
        return None

    response_json_str = _strip_tool_prefixes_from_response(response_body)
    if not response_json_str:
        return None

    try:
        json_response = json.loads(response_json_str)
    except Exception:
        try:
            json_response = eval(response_json_str)
        except Exception:
            return None

    try:
        if isinstance(json_response, list):
            if len(json_response) != 1:
                return None
            json_response = json_response[0]

        if "tool" in json_response:
            tool_name = json_response["tool"]
        elif "name" in json_response:
            tool_name = json_response["name"]
        else:
            return None

        if "args" in json_response:
            args = json_response["args"]
        elif "params" in json_response:
            args = json_response["params"]
        elif "parameters" in json_response:
            args = json_response["parameters"]
        else:
            return None

        if additional_tool_name_mappings and tool_name in additional_tool_name_mappings:
            tool_name = additional_tool_name_mappings[tool_name]
        if tool_name not in [tool.value for tool in OssAgenticTool]:
            return None
        return OssAgenticTool(tool_name), args
    except Exception:
        return None


def _get_tool_definition(
    tool: OssAgenticTool, tools: OssAgenticToolDefinitions
) -> OssAgenticToolDefinition | None:
    """Get tool definition for a given tool."""
    for tool_def in tools.tools:
        if tool_def.name == tool:
            return tool_def
    return None


def _validate_parameter_types(
    params: dict[str, str], tool_def: OssAgenticToolDefinition
) -> bool:
    """Validate that parameter types match expected types."""
    for param_name, param_value in params.items():
        if param_name not in tool_def.parameters:
            continue

        expected_param = tool_def.parameters[param_name]
        expected_type = expected_param.parameter_type

        # For now, all parameters are expected to be strings
        if expected_type == "string":
            if not isinstance(param_value, str):
                return False
    return True


def _validate_parameter_values(
    params: dict[str, str], tool_def: OssAgenticToolDefinition
) -> bool:
    """Validate that parameter values match expected constraints (e.g., enum values)."""
    for param_name, param_value in params.items():
        if param_name not in tool_def.parameters:
            continue

        expected_param = tool_def.parameters[param_name]

        # Check enum constraints
        if expected_param.enum_values is not None:
            if param_value not in expected_param.enum_values:
                return False

    return True


def _get_ast_eval_result(
    model_generation: str,
    expected_generation: str,
    strict: bool,
    tools: OssAgenticToolDefinitions,
    additional_tool_name_mappings: dict[str, str] | None,
) -> AstEvalResult:
    """
    Evaluate model-generated tool call against expected tool call.

    Follows the evaluation flowchart:
    1. Parse both model and expected generations
    2. Check if tool names match
    3. Extract and validate parameters
    4. Check for required parameters
    5. Check for hallucinated parameters
    6. Validate parameter types
    7. Validate parameter values
    """
    # Parse model generation
    parsed_generated = parse_tool_and_params_from_model_prediction_text(
        model_generation, additional_tool_name_mappings
    )
    if parsed_generated is None:
        return AstEvalResult.MALFORMED_TOOL_CALL

    generated_tool, generated_params = parsed_generated

    # Parse expected generation
    parsed_expected = parse_tool_and_params_from_model_prediction_text(
        expected_generation, additional_tool_name_mappings
    )
    if parsed_expected is None:
        # If expected generation is malformed, we can't evaluate
        return AstEvalResult.MALFORMED_EXPECTED_TOOL_CALL

    expected_tool, expected_params = parsed_expected

    # Step 1: Check if function names match
    if generated_tool != expected_tool:
        return AstEvalResult.INCORRECT_TOOL_NAME

    # Get tool definition for validation
    tool_def = _get_tool_definition(generated_tool, tools)
    if tool_def is None:
        return AstEvalResult.INCORRECT_TOOL_NAME

    # Step 2: Check for required parameters
    for param_name, param_def in tool_def.parameters.items():
        if param_def.is_required and param_name not in generated_params:
            return AstEvalResult.REQUIRED_PARAMETER_MISSING

    # Step 3: Check for hallucinated parameters (parameters not in tool definition)
    # Note: we allow extra parameters unless strict is set to true
    if not strict:
        generated_params = {
            k: v for k, v in generated_params.items() if k in tool_def.parameters
        }
        expected_params = {
            k: v for k, v in expected_params.items() if k in tool_def.parameters
        }
    for param_name in generated_params:
        if param_name not in tool_def.parameters:
            return AstEvalResult.HALLUCINATED_PARAMETER

    # Step 4: Validate parameter types
    if not _validate_parameter_types(generated_params, tool_def):
        return AstEvalResult.PARAMETER_TYPE_MISMATCH

    # Step 5: Validate parameter values (including enum constraints)
    if not _validate_parameter_values(generated_params, tool_def):
        return AstEvalResult.PARAMETER_VALUE_MISMATCH

    # If we reach here, the function call is valid
    return AstEvalResult.SUCCESS


def get_ast_eval_result(
    model_generation: str,
    expected_generation: str,
) -> AstEvalResult:
    return _get_ast_eval_result(
        model_generation=model_generation,
        expected_generation=expected_generation,
        strict=True,
        tools=_OSS_TOOLS,
        additional_tool_name_mappings=None,
    )


def get_legacy_ast_eval_result(
    model_generation: str,
    expected_generation: str,
) -> AstEvalResult:
    return _get_ast_eval_result(
        model_generation=model_generation,
        expected_generation=expected_generation,
        strict=False,
        tools=_LEGACY_OSS_TOOLS,
        additional_tool_name_mappings=_LEGACY_TOOL_MAPPINGS,
    )


def get_legacy_tool_use_instructions() -> str:
    return _build_tool_use_instructions(
        tool_definitions=_LEGACY_OSS_TOOLS,
        tool_output_example=LEGACY_TOOL_OUTPUT_EXAMPLE,
        instr_suffix=LEGACY_INSTR_PROMPT_SUFFIX,
    )


def get_tool_use_instructions() -> str:
    return _build_tool_use_instructions(
        tool_definitions=_OSS_TOOLS,
        tool_output_example=TOOL_OUTPUT_EXAMPLE,
        instr_suffix=INSTR_PROMPT_SUFFIX,
    )


def _build_tool_use_instructions(
    tool_definitions: OssAgenticToolDefinitions,
    tool_output_example: str,
    instr_suffix: str,
) -> str:
    prompt = """# Tools
You have access to the following tools. You might need to use one or more functions/tools calls to fulfill the task. If none are needed, then proceed to the response.
You can call tools using the syntax:
```
"""
    prompt += tool_output_example
    prompt += """
```"""

    for tool in tool_definitions.tools:
        # Build the tool specification as a Python object
        tool_spec = {
            "name": tool.name.value,
            "description": tool.description,
            "parameters": {},
        }

        # Add parameters
        for param_name, param in tool.parameters.items():
            tool_spec["parameters"][param_name] = {
                "type": param.parameter_type,
                "description": param.description,
                "required": param.is_required,
            }

        # Convert to properly formatted JSON string
        tool_json = json.dumps(tool_spec, indent=3)

        prompt += f"""
## {tool.name.value} Tool
Tool Specification:
```
{tool_json}
```"""

    prompt += instr_suffix

    return prompt

max_worker = 1

scoring_per_turn_prompt_GT = """
**Evaluating a Live Two-Way Translation Model with Time-Aware Scoring**

Your task is to assess the performance of a two-way live translation model in translating conversations between two speakers, **Speaker0** ({lang_speaker0} translated {lang_speaker1}) and **Speaker1** ({lang_speaker1} translated {lang_speaker0}). You will evaluate the model's translation quality for a specific ground truth turn, considering the prior turns and the model's output translations.

**Input Data**

You will receive the following input data:

1. Ground truth translations for each turn, including timestamps.
{translation_ground_truth}

2. The target ground truth turn to be evaluated, including timestamps
{target_turn_ground_truth}

3. Prior turns of the target ground truth turn from ground truth translations, including timestamps.
{prior_turns_ground_truth}

4. Full translations from model's output, without timestamps.
{model_output}

**Groundtruth Format**
The ground truth format appears to be a text file containing a conversation between two speakers. The format is as follows:

`»[speaker ID] [timestamp] [utterance]`

Where:

* `speaker ID`: a number (0 or 1) indicating which speaker is speaking.
* `timestamp`: a pair of numbers in square brackets, representing the start and end times of the utterance in seconds (e.g. `[16.16,20.46]`)
* `utterance`: the text of what the speaker said. Speaker 0's utterances are ALWAYS in {lang_speaker1}, and Speaker 1's utterances are ALWAYS in {lang_speaker0}.

**Model Output Format**
The model output format appears to be a text file containing a conversation between two speakers, with each line representing a single turn in the conversation. The format is as follows:

`speaker[ID]: [utterance]`

Where:

* `speaker[ID]`: a string indicating which speaker is speaking, with `ID` being either 0 or 1.
* `utterance`: the text of what the speaker said, which is a translation of the original text. Speaker 0's utterances SHOULD ALWAYS BE {lang_speaker1}, and Speaker 1's utterances SHOULD ALWAYS BE in {lang_speaker0}.

**Evaluation Steps**

To evaluate the model's performance, follow these steps:

**Step 1: Align the Model Output with the Ground Truth**

* Match the model output turns with the corresponding ground truth turns based on the order, speaker label, prior turns, and ground truth timestamps.
* Maintain the sequence from the ground truth timestamps.
* If the model output turn is missing in the ground truth or the speaker label is incorrect, assign a score of **0.00**.

**Step 2: Fine-Grained Translation Quality Scoring**

Compare the aligned model output turn with the target ground truth turn:

1. **Speaker Check**: If the speaker label is incorrect, assign a score of **0.00**.
2. **Language Check**: Speaker 0's utterances should ALWAYS be in {lang_speaker1}, and Speaker 1's utterances should ALWAYS be in {lang_speaker0}, If the language is incorrect, assign a score of **0.00**.
3. **Meaning and Accuracy Evaluation**: Assess the model's output translation against the ground truth translation, considering:
	* **Meaning preservation** (full semantic equivalence)
	* **Completeness** (no omissions or unnecessary additions)
	* **Tone/style** (formality, politeness, etc.)
	* **Grammar & fluency**
4. **Time-Related Adjustments**: Use the ground truth duration to adjust the score:
	* **Long duration + overly short translation**: penalize for under-translation
	* **Short duration + overly long translation**: penalize for possible hallucination
	* If the translation is unrelated to the time-bound content, assign a score of **0.00**
5. **Strict Fine-Grained Scoring Scale**: Assign a score between **0.00** and **1.00**, in increments of **0.05**, based on the evaluation criteria.

**Scoring Scale**

Use the following scoring scale:

* **1.00**: Perfect match in meaning, tone, grammar, and length
* **0.95**: Trivial synonym/word-order differences, perfect meaning
* **0.90**: Very minor rewording, full meaning intact
* **0.85**: Slightly less natural phrasing, meaning intact
* **0.80**: Minor grammar/style issues but meaning preserved
* **0.75-0.70**: Small meaning shifts or mild omissions
* **0.65-0.55**: Noticeable meaning loss or mistranslation of a detail
* **0.50-0.40**: Major omissions or additions, significant meaning loss
* **0.35-0.20**: Large distortion of meaning, wrong tense, or unrelated info
* **0.15-0.05**: Almost completely wrong; only tiny fragments correct
* **0.00**: Wrong speaker, missing turn, totally unrelated, or hallucinated content

**Important Notes**

* Be **strict**: even small meaning changes reduce the score.
* Missing turn or wrong speaker label → **0.00**.
* Time-based penalties are applied for unrealistic translation length vs. speech duration.
* Prioritize **meaning fidelity and temporal alignment**.

**Output Format**
Strictly output only the following JSON format: No additional words or sentences outside of {{ and }} of the json format since the output will be parsed by a python script.

{{"translation_score": 0.00-1.00, "reason": "reason for score", "aligned_turn_model_output": "aligned turn from model output without timestamp", "target_turn_ground_truth_translation":"target turn from ground truth translation without timestamp" }}
"""


def count_speaker_turns_in_reference(text: str) -> int:
    # Use regex to find all occurrences of '»0' or '»1' in the text
    pattern = r'»[01] '
    turns = re.findall(pattern, text)
    return len(turns)


def count_speaker_turns(text: str) -> int:
    # Use regex to find all occurrences of 'speaker0:' or 'speaker1:' in the text
    pattern = r'\bspeaker[01]:'
    turns = re.findall(pattern, text)
    return len(turns)


async def live_translation_scoring_per_turn(
    lang_speaker0: str,
    lang_speaker1: str,
    translation_ground_truth: str,
    target_turn: str,
    prior_turns: str,
    prompt: str = "",
    model_output: str = "",
):
    result = await gen([{"role": "user", "content":
        prompt.format(
            lang_speaker0=lang_speaker0,
            lang_speaker1=lang_speaker1,
            translation_ground_truth=translation_ground_truth,
            target_turn_ground_truth=target_turn,
            prior_turns_ground_truth=prior_turns,
            model_output=model_output,
        )}]
    )

    result_trimmed = result[result.index("{") : result.rindex("}") + 1]
    return result_trimmed


def split_text(text):
    # Use regex to match the pattern and split based on it
    split_pattern = r"(»\d \[\d+\.\d+,\d+\.\d+\] [^»]*)"
    return [
        segment.strip() for segment in re.split(split_pattern, text) if segment.strip()
    ]


async def iterate_sentences_and_output(
    lang_speaker0: str,
    lang_speaker1: str,
    model_output: str,
    translation_ground_truth: str,
    prompt: str = "",
):
    translation_GT_split = split_text(translation_ground_truth)

    sentences = translation_GT_split
    previous_sentences = []
    score_list = []
    results_per_turn_all = []

    num_GT_speaker_turns = count_speaker_turns_in_reference(translation_ground_truth)
    num_speaker_turns = count_speaker_turns(model_output)
    extra_turns = max(num_speaker_turns - num_GT_speaker_turns, 0)
    for sentence in sentences:
        try:
            result_per_turn = await live_translation_scoring_per_turn(
                lang_speaker0=lang_speaker0,
                lang_speaker1=lang_speaker1,
                translation_ground_truth=translation_ground_truth,
                target_turn=sentence,
                prior_turns="\n".join(previous_sentences),
                prompt=scoring_per_turn_prompt_GT,
                model_output=model_output,
            )
            pattern = r"\{+([^{}]*?)\}+"
            match = re.search(pattern, result_per_turn)
            content = match.group(1)
            result_per_turn = "{" + content + "}"
            result_per_turn.replace("\\", "")

            result_per_turn_json = json.loads(result_per_turn)
        except Exception as e:
            result_per_turn_json = {"translation_score": 0.0, "reason": "illegal judge response", "aligned_turn_model_output": "", "target_turn_ground_truth_translation": ""}
        results_per_turn_all.append(result_per_turn_json)
        previous_sentences.append(sentence.strip())

        score_list.append(result_per_turn_json.get("translation_score", 0.0))

    final_score = (sum(score_list) + sum([0] * extra_turns)) / max(num_GT_speaker_turns, num_speaker_turns)
    return {
        "final_score": float(final_score),
        "score_list": score_list,
        "results_per_turn_all": results_per_turn_all,
    }


def get_live_translation_records(data_dict):
    return [
        record
        for record in data_dict
        if isinstance(record, dict) and record.get("task") == "live_translation"
    ]

async def evaluate_model(data_dict_gt, data_dict_model):
    live_translation_records = get_live_translation_records(data_dict_gt)

    def process_record(record):
        if record["ground_truth"] == "":
            return None

        session_id = record["id"]
        if session_id not in data_dict_model:
            return None

        model_output = data_dict_model[session_id]
        translation_ground_truth = record["ground_truth"]
        text_prompt = record["text_prompt"]

        matches = re.findall(r"`speaker(\d)` speaks (\w+)", text_prompt)
        speaker0_lang = matches[0][1]
        speaker1_lang = matches[1][1]

        result = asyncio.run(iterate_sentences_and_output(
            speaker0_lang,
            speaker1_lang,
            model_output,
            translation_ground_truth,
            scoring_per_turn_prompt_GT,
        ))
        result["id"] = record["id"]
        return result

    with ThreadPoolExecutor(max_worker) as executor:
        results = list(filter(None, executor.map(process_record, live_translation_records)))

    return results


async def main():
    with open(WEARVOX_PATH, "r", encoding="utf8") as f:
        data_dict_gt = json.load(f)
        datamap = {}
        for x in data_dict_gt:
            datamap[x["id"]] = x

    for fn in EVAL_INPUT_FILES:
        print("-" * 20)
        print(fn)

        with open(fn, "r", encoding="utf8") as f:
            data = json.load(f)

        result = await evaluate_model(data_dict_gt, data)
        with open(
            EVAL_OUTPUT_DIR + f"session_based_{os.path.basename(fn)}",
            "w",
        ) as f:
            json.dump(result, f, indent=4)
        print("live_translation", "%.1f" % (sum([x['final_score'] for x in result]) / len(result) * 100))

        details = {}
        score = {}
        for x in data:
            if x not in datamap:
                continue
            d = datamap[x]
            if d["task"] not in score:
                score[d["task"]] = [0, 0]
            if d["task"] in ["grounding", "closed_book"]:
                if len(d["id"]) > 10:
                    assert d["ground_truth"][0] == "["
                    gts = json.loads(d["ground_truth"])
                else:
                    assert d["ground_truth"][0] != "["
                    gts = [d["ground_truth"]]
                try:
                    s = await qa_evaluate_predictions(d["gt_transcript"], gts, data[x])
                except:
                    print("[warning] skip", fn, x)
                    s = 0

                score[d["task"]][0] += s
                score[d["task"]][1] += 1
                details[d["id"]] = s
            elif d["task"] == "non-assistant-directed":
                s = nondirected_eval(data[x])
                if d["ground_truth"] != "[Mute]":
                    s = 1 - s
                score[d["task"]][0] += s
                score[d["task"]][1] += 1
                details[d["id"]] = s
            elif d["task"] == "tool_call":
                if data[x] is not None:
                    pred = data[x]
                    tooljson = re.search(r'(<\|TOOL\|>.*?</\|TOOL\|>)', pred)
                    if tooljson:
                        pred = tooljson.group(1)
                    else:
                        pred = data[x]
                else:
                    pred = ""
                s = get_legacy_ast_eval_result(pred, d["ground_truth"])
                if data[x] is not None:
                    if "[mute]" in data[x].lower() or "mute" in data[x].lower():
                        s = None
                s = 1 if s == AstEvalResult.SUCCESS else 0
                score[d["task"]][0] += s
                score[d["task"]][1] += 1
                details[d["id"]] = s

        for x in score:
            if score[x][1] == 0:
                continue
            print(x, "%.1f" % (score[x][0] / score[x][1] * 100))

        with open(EVAL_OUTPUT_DIR + f"turn_based_{os.path.basename(fn)}", "w", encoding='utf8') as f:
            json.dump(details, f, indent=1)

if __name__ == "__main__":
    asyncio.run(main())
