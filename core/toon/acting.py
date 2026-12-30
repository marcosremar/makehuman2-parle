"""
    License information: data/licenses/makehuman_license.txt

    What one can try on a finished person: faces, the clips by what they are for, and how a face speaks. No Qt; the tab that shows it is `gui/toon/panels/play.py`.

        spread(FACES["laugh"].does, figure.expressions)      # {"mouthSmileLeft": 1.0, "mouthSmileRight": 1.0, "jawOpen": ...}: what `View.show_face` takes
        speaking(face, speech.at(1.2))                       # that face while it says something
        by_groups(figure.clips)                              # {"still": ["idle", ...], ...}: only what this person has; what nobody has named stands under "others"

    A face is a mix of the expressions every finished person has, at most seven of them. A name without a side stands for both.
"""
from dataclasses import dataclass

SIDES = ("Left", "Right")
# What the mouth does. While somebody speaks it is the speech that says so.
OF_THE_MOUTH = ("viseme_", "jaw", "mouth", "tongue")
# How much of a smile, with the cheeks it lifts, or of drawn down corners stays while they speak.
OF_A_SMILE, STAYS = ("mouthSmile", "mouthFrown", "cheekSquint"), 1 / 3


@dataclass(frozen=True)
class Look:
    label: tuple                  # Portuguese, English
    does: dict                    # {expression: 0 to 1}


# (Chosen by eye on people of both casts. More than a third of `eyeSquint`, or half of `cheekSquint` with it, and the eye of some comes through its lower lid.)
FACES = {
    "calm": Look(("Neutro", "Neutral"), {}),
    "smile": Look(("Sorriso", "Smile"), {"mouthSmile": 0.7, "cheekSquint": 0.3, "eyeSquint": 0.1, "browOuterUp": 0.15}),
    "laugh": Look(("Risada", "Laugh"), {"mouthSmile": 0.75, "jawOpen": 0.65, "cheekSquint": 0.45, "eyeSquint": 0.3, "eyeBlink": 0.12, "browInnerUp": 0.3,
                                        "browOuterUp": 0.3}),
    "sad": Look(("Triste", "Sad"), {"mouthFrown": 0.75, "browInnerUp": 1.0, "eyeBlink": 0.22, "mouthPucker": 0.15}),
    "angry": Look(("Bravo", "Angry"), {"browDown": 1.0, "eyeSquint": 0.25, "eyeWide": 0.2, "mouthFrown": 0.45, "mouthPress": 0.5}),
    "surprised": Look(("Surpreso", "Surprised"), {"browInnerUp": 1.0, "browOuterUp": 1.0, "eyeWide": 1.0, "jawOpen": 0.7, "mouthPucker": 0.45}),
    "tired": Look(("Cansado", "Tired"), {"eyeBlink": 0.5, "browInnerUp": 0.4, "mouthFrown": 0.35, "jawOpen": 0.06}),
    "wink": Look(("Piscadela", "Wink"), {"eyeBlinkLeft": 1.0, "cheekSquintLeft": 0.7, "mouthSmileLeft": 0.9, "mouthSmileRight": 0.5,
                                         "browOuterUpRight": 0.3}),
    "one_brow": Look(("Desconfiado", "Doubting"), {"browOuterUpLeft": 1.0, "browDownRight": 0.7, "eyeSquintRight": 0.35, "mouthPress": 0.35,
                                                   "mouthSmileLeft": 0.2}),
}
# What is moved by hand, by the part of the face: (expression, label). Of what has a left and a right each can also be moved by itself.
BY_HAND = {
    ("Boca", "Mouth"): (("mouthSmile", ("Sorriso", "Smile")), ("mouthFrown", ("Cantos para baixo", "Corners down")), ("jawOpen", ("Aberta", "Open")),
                        ("mouthPucker", ("Bico", "Pursed"))),
    ("Olhos", "Eyes"): (("eyeBlink", ("Fechados", "Shut")), ("eyeSquint", ("Apertados", "Narrowed")), ("eyeWide", ("Arregalados", "Wide"))),
    ("Sobrancelhas", "Brows"): (("browOuterUp", ("Para cima", "Up")), ("browDown", ("Para baixo", "Down")), ("browInnerUp", ("Meio para cima", "Middle up"))),
}

# The clips there are, by what they are for: {group: (label, {clip: label})}. All are Portuguese first.
CLIPS = {
    "still": (("Parado", "Standing"), {
        "idle": ("Parado", "Standing"), "idleBreathing": ("Respirando", "Breathing"), "idleFemale": ("À vontade", "At ease"),
        "idleWeightShift": ("Trocar o pé", "Shift weight")}),
    "walking": (("Andando", "Walking"), {
        "walk": ("Andar", "Walk"), "walkFemale": ("Andar leve", "Light walk"), "walkFeminine": ("Andar elegante", "Graceful walk"),
        "walkStrut": ("Desfilar", "Strut"),
        "maleWalk": ("Andar firme", "Firm walk"), "maleWalkConfident": ("Andar confiante", "Confident walk"), "maleWalkRelaxed": ("Andar tranquilo", "Relaxed walk"),
        "walkTexting": ("Com o celular", "Texting"), "maleWalkTexting": ("Com o celular 2", "Texting 2"), "jogging": ("Correr", "Jog"),
        "startWalk": ("Começar", "Set off"), "stopWalk": ("Parar", "Stop"), "maleStartWalk": ("Começar 2", "Set off 2"), "maleStopWalk": ("Parar 2", "Stop 2"),
        "turnLeft90": ("Virar à esquerda", "Turn left"), "turnRight90": ("Virar à direita", "Turn right"), "turn180": ("Meia-volta", "About turn"),
        "maleTurn180": ("Meia-volta 2", "About turn 2")}),
    "talking": (("Conversando", "Talking"), {
        "talking": ("Falar", "Talk"), "talkConversation": ("Bater papo", "Chat"), "talkArmSide": ("Com um braço", "With one arm"),
        "talkHandsForward": ("Com as mãos", "With both hands"), "talkQuestionOneHand": ("Perguntar", "Ask"), "talkQuestionTwoHands": ("Perguntar 2", "Ask 2"),
        "talkAmused": ("Achar graça", "Amused"), "tellingSecret": ("Contar segredo", "Tell a secret"), "counting": ("Contar nos dedos", "Count"),
        "pointing": ("Apontar", "Point"), "reachingOut": ("Estender a mão", "Reach out")}),
    "answering": (("Respondendo", "Answering"), {
        "acknowledging": ("Entendi", "I see"), "agreeing": ("Concordar", "Agree"), "nodYesFirm": ("Sim", "Yes"), "shakeNo": ("Não", "No"),
        "shakeNoFirm": ("Não mesmo", "No way"),
        "shrugging": ("Sei lá", "Who knows"), "whateverGesture": ("Tanto faz", "Whatever"), "dismissingHand": ("Deixa pra lá", "Never mind"), "waving": ("Acenar", "Wave"),
        "blowKiss": ("Mandar beijo", "Blow a kiss"), "thankful": ("Agradecer", "Give thanks"), "thinking": ("Pensar", "Think")}),
    "feeling": (("Sentimentos", "Feelings"), {
        "happyGesture": ("Alegre", "Happy"), "excited": ("Animado", "Excited"), "laughing": ("Rir", "Laugh"), "surprised": ("Surpreso", "Surprised"),
        "reactingSurprised": ("Levar um susto", "Startled"), "relievedSigh": ("Aliviado", "Relieved"), "disappointed": ("Decepcionado", "Disappointed"),
        "rejected": ("Rejeitado", "Rejected"), "angryGesture": ("Irritado", "Annoyed"),
        "yellingAngry": ("Gritar bravo", "Yell in anger"), "yellOut": ("Gritar", "Yell"), "terrified": ("Apavorado", "Terrified"),
        "shakingItOff": ("Sacudir a poeira", "Shake it off")}),
    "sitting": (("Sentado", "Sitting"), {}),
}
OTHERS = ("Outros", "Others")
# Seen from farther off: one wants to see the feet.
WITH_THE_FEET = ("walking", "sitting")


def spread(does, there):
    """What a face does in the names a figure has (`there`): one without a side goes to both, and what this figure can not do is left out."""
    found = {}
    for name, much in does.items():
        for one in (name, *(name + side for side in SIDES)):
            if one in there and much:
                found[one] = max(found.get(one, 0.0), float(much))
    return found


def between(one, other, share):
    """The face on the way from one to the other."""
    return {name: (1 - share) * one.get(name, 0.0) + share * other.get(name, 0.0) for name in {**one, **other}}


def speaking(face, said):
    """A face that says something: the mouth does what is said and keeps a little of the smile, the brows and the eyes stay as they are, and a blink goes over all."""
    found, shut = dict(said), said.get("viseme_PP", 0.0)
    for name, much in face.items():
        if name.startswith(OF_A_SMILE):
            # Smiles and cheeks lift the upper lip, on some by 6 mm: at a p, b or m they give way, or the lips would not shut.
            much *= STAYS * (1 - shut)
        elif name.startswith(OF_THE_MOUTH):
            continue
        found[name] = max(found.get(name, 0.0), much)
    return found


def by_groups(clips):
    """{group: its clips} of those there are, in the order of CLIPS; a group nobody has anything of is not there. Clips that sit are known by their name."""
    found = {group: [name for name in named if name in clips] for group, (_, named) in CLIPS.items()}
    known = {name for _, named in CLIPS.values() for name in named}
    found["sitting"] += sorted(name for name in clips if name not in known and "sit" in name.lower())
    found["others"] = sorted(name for name in clips if name not in known and name not in found["sitting"])
    return {group: names for group, names in found.items() if names}


def clip_label(name):
    """What a clip is called in the window; one nobody has named goes by the name it has."""
    return next((named[name] for _, named in CLIPS.values() if name in named), (name, name))


def group_label(group):
    return CLIPS[group][0] if group in CLIPS else OTHERS
