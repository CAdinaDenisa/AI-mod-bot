
import os
from dotenv import load_dotenv
import discord
from transformers import pipeline
from responses import RESPONSES

load_dotenv()


TOKEN = os.getenv("DISCORD_TOKEN")

classifier = pipeline(
    "text-classification",
    model="unitary/unbiased-toxic-roberta",
    top_k=None
)

intents = discord.Intents.default()
intents.message_content = True

client = discord.Client(intents=intents)

@client.event
async def on_ready():
    print(f'Logged in as {client.user}')

@client.event
async def on_message(message):

    if message.author == client.user:
        return

    results = classifier(message.content)

    scores = {}

    for item in results[0]:
        label = item['label']
        score = item['score']
        scores[label] = score

    category = max(scores, key=scores.get)
    confidence = scores[category]

    print(scores)

    if confidence > 0.7:

        response = RESPONSES.get(
            category,
            "Please be respectful."
        )

        await message.channel.send(response)

client.run(TOKEN)