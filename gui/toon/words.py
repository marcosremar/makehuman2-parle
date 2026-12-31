"""
    License information: data/licenses/makehuman_license.txt

    All that the cartoon editor says, Portuguese first (who uses it) and English beside it.

        say("undo")                                              # "Desfazer"
        say({"pt": "Largura do nariz", "en": "Nose width"})      # wherever a word is asked for, a pair of one's own does as well
        add({"hair_long": ("Comprimento", "Length")})            # a tab brings its own words along: `WORDS` in its file

    TOON_LANGUAGE=en shows the English ones.
"""
import os

LANGUAGE = "en" if os.environ.get("TOON_LANGUAGE", "pt").lower().startswith("en") else "pt"

WORDS = {
    "editor": ("Editor de cartoon", "Cartoon editor"),
    # tabs
    "body": ("Corpo", "Body"), "face": ("Rosto", "Face"), "skin": ("Pele", "Skin"), "hair": ("Cabelo", "Hair"), "clothes": ("Roupa", "Clothes"),
    "worn": ("Acessórios", "Accessories"), "play": ("Expressões", "Expressions"), "mix": ("Variar", "Vary"), "export": ("Exportar", "Export"),
    # above
    "people": ("Pessoas", "People"), "undo": ("Desfazer", "Undo"), "redo": ("Refazer", "Redo"), "save": ("Salvar", "Save"), "before": ("Como era", "As it was"),
    "before_tip": ("Segure para ver como era no começo (tecla A)", "Hold to see how it was at the start (key A)"), "name": ("Nome", "Name"),
    "nothing_undo": ("Nada para desfazer", "Nothing to undo"), "nothing_redo": ("Nada para refazer", "Nothing to redo"),
    # the views
    "look_whole": ("Corpo", "Figure"), "look_bust": ("Busto", "Bust"), "look_face": ("Rosto", "Face"), "look_back": ("Costas", "Back"),
    "look_tip": ("Arraste para girar. Botão direito para mover. Rodinha para aproximar.", "Drag to turn. Right button to move. Wheel to go nearer."),
    "pull": ("Puxar", "Pull"), "pull_tip": ("Pegue o nariz, o queixo, a barriga e puxe (tecla P). Fora do boneco, arrastar continua girando.",
                                              "Take the nose, the chin, the belly and pull (key P). Beside the figure, dragging still turns it."),
    "pull_on": ("Puxe direto no boneco: nariz, queixo, bochecha, barriga…", "Pull at the figure itself: nose, chin, cheek, belly…"),
    "pull_nothing": ("Para esse lado não dá. Gire o boneco e puxe de novo.", "Not that way. Turn the figure and pull again."),
    "first_time": ("Arraste o boneco para girar. Role para chegar perto.", "Drag the figure to turn it. Scroll to go nearer."),
    # rows
    "more": ("Mais", "More"), "give_back": ("Voltar como era", "Give it back"), "free_colour": ("Outra cor", "Another colour"), "all_back": ("Voltar tudo desta aba", "Give all of this tab back"),
    "pick_colour": ("Escolha a cor", "Choose the colour"), "type_number": ("Para digitar um número: clique duas vezes no nome", "To type a number: double click on the name"),
    # what it tells
    "saved": ("Salvo: {name}", "Saved: {name}"), "not_saved": ("Não consegui salvar: {why}", "Could not save: {why}"), "opened": ("{name}", "{name}"),
    "not_opened": ("Não consegui abrir {name}: {why}", "Could not open {name}: {why}"), "no_figure": ("não achei o modelo dessa pessoa", "the model of this person is not there"),
    "keep_question": ("Salvar as mudanças em {name}?", "Save the changes to {name}?"), "keep": ("Salvar", "Save"), "drop": ("Não salvar", "Do not save"), "cancel": ("Cancelar", "Cancel"),
    "undone": ("Desfeito: {what}", "Undone: {what}"), "redone": ("Refeito: {what}", "Done again: {what}"), "change": ("mudança", "change"),
    # the library
    "own_people": ("Suas pessoas", "Your people"), "rio_people": ("Do Rio", "From Rio"), "cast_people": ("Elenco", "The cast"), "search": ("Procurar", "Search"), "copy": ("Duplicar", "Copy"), "take_away": ("Apagar", "Delete"),
    "made_people": ("Criadas por frase", "Made from a phrase"), "new_person": ("Criar alguém novo", "Make somebody new"),
    "new_phrase": ("Ex.: mulher negra de 28 anos, alta, vestido amarelo", "In Portuguese: mulher negra de 28 anos, alta, vestido amarelo"), "new_phrase_name": ("Como a pessoa é", "What the person is like"),
    "new_name": ("Nome", "Name"), "new_go": ("Criar", "Make"), "new_halt": ("Parar", "Stop"), "new_at": ("Criando {name}: {step}… Leva alguns minutos, pode continuar trabalhando.", "Making {name}: {step}… It takes some minutes, you can go on working."),
    "new_done": ("Pronto: {name}. Toque na foto para abrir.", "Ready: {name}. Press the picture to open them."), "new_stopped": ("Parado. Ninguém foi criado.", "Stopped. Nobody was made."),
    "new_somebody": ("alguém", "somebody"), "new_missed": ("Não entendi, ou ainda não sei fazer: {what}.", "Not understood, or not to be made yet: {what}."),
    "new_woman": ("A frase não diz se é homem ou mulher: fiz uma mulher.", "The phrase does not say man or woman: it is a woman."),
    "nobody_own": ("Ainda não há ninguém aqui. Escolha alguém abaixo, mude e salve.", "Nobody is here yet. Choose somebody below, change them and save."),
    "nobody_start": ("Não achei nenhum modelo pronto neste computador.", "No finished model was found on this computer."),
    "take_away_question": ("Apagar {name}? O arquivo vai para a pasta lixo da biblioteca.", "Delete {name}? The file goes to the folder lixo of the library."),
    "no_bare": ("Desta pessoa só tenho a roupa que ela já veste. Dá para mudar cores e estampas; para trocar a peça, comece por outra pessoa.",
                "Of this person only the clothes they wear are there. Colours and prints can be changed; to change the garment, start from somebody else."),
    "not_made": ("Não consegui fazer: {what}", "Could not make: {what}"), "making": ("Fazendo: {what}…", "Making: {what}…"),
    # the parts of a figure
    "part_skin": ("pele", "skin"), "part_eyes": ("olhos", "eyes"), "part_brows": ("sobrancelhas", "brows"), "part_lashes": ("cílios", "lashes"), "part_mouth": ("boca", "mouth"),
    "part_beard": ("barba", "beard"), "part_hair": ("cabelo", "hair"), "part_top": ("parte de cima", "top"), "part_bottom": ("parte de baixo", "bottom"), "part_shoes": ("calçado", "shoes"),
    "part_worn": ("acessórios", "accessories"),
    # the groups of the plain sliders
    "group_head": ("Cabeça", "Head"), "group_body": ("Corpo", "Body"), "group_eyes": ("Olhos", "Eyes"), "group_nose": ("Nariz", "Nose"), "group_mouth": ("Boca", "Mouth"),
    "group_ears": ("Orelhas", "Ears"), "group_brows": ("Sobrancelhas", "Brows"), "group_jaw": ("Queixo e mandíbula", "Chin and jaw"), "group_cheeks": ("Bochechas", "Cheeks"),
    "group_arms": ("Braços", "Arms"), "group_legs": ("Pernas", "Legs"), "group_trunk": ("Tronco", "Trunk"),
}


def add(words):
    WORDS.update(words)


def say(what, /, **filled):
    """The word in the language of the window: `what` is one of WORDS or a pair {"pt": ..., "en": ...}; anything else is said as it is."""
    if isinstance(what, dict):
        text = what.get(LANGUAGE) or what.get("pt") or next(iter(what.values()), "")
    elif isinstance(what, tuple):
        text = what[LANGUAGE == "en"]
    else:
        text = WORDS[what][LANGUAGE == "en"] if what in WORDS else str(what)
    return text.format(**filled) if filled else text
