"""Tests for the local redaction tool. Every name, number and company here is invented."""

# ruff: noqa: E501  (the sample exports mirror the real layout, which has long lines)

import json
import zipfile

import pytest

from tools.redact import (
    AGENT_NAME,
    PERSON,
    TEAMMATE,
    UNKNOWN,
    RedactionError,
    Redactor,
    build_vocabulary,
    find_leaks,
    find_names,
    load_config,
    main,
    read_text,
)

REFERENCE = """
hello how can help you today my name and will be helping check missing payroll direct
deposit please allow me moment while look into your case thank welcome anything else
the for with that this was not received paid last week manager said should call team
interaction details report title run date time table number type state reason closed
complete further action short description work notes opened assigned assignment group
chat agents transcript conversation timing out are still there see article request
employee email phone birthday social link central standard created ticket follow
"""

CHAT_ONE = """Interaction Details

page 1

Report Title: Run Date and Time: Run by: Table name:

Interaction Details 2030-01-05 10:00:00 Central Standard Time Quillfeather, Odalys interaction

Number: Type: State: State Reason:

IMS0100001 Chat Closed Complete No Further Action

Short description: Missing check Work notes: 2030-01-05 09:40:00 - Brambleworth Tovin, Ignatius (Work notes) Calliope is missing a check.

Opened for: Assigned At: Assignment group: Assigned to:

Zephyrine, Calliope 2030-01-05 09:30:00 Live Chat Agents Brambleworth Tovin, Ignatius

Transcript: [09:30] Agent, Virtual: Hello, how can I help you today?
[09:31] Zephyrine, Calliope: hello my employee number is 12345678, email calliope.z@examplecorp.com, phone 615-555-0142, social 123-45-6789, birthday 03/14/1988. My manager Thaddeus Okonkwo-Reyes said payrol was not recieved last week. zorblat
[09:32] Agent: Hello my name is Ignatius and I will be helping you today! Thank you CALLIOPE. Please allow me a moment while I look into Calliope's case with Vexmoor.
[09:35] Agent: @U[/sc_request.do?sys_id=0123456789abcdef0123456789abcdef|UR0055501] Please see KB0099999 and https://portal.examplecorp.com/help for the Florbex Works payroll team. Ticket UR0055501 was created.
[09:36] System: The conversation is timing out, please see if you are still there.

Related List Title: Table name:

Task List task

Run By : Quillfeather, Odalys

Number IMS0100001 UR0055501
"""

CHAT_TWO = """Interaction Details 2030-01-06 11:00:00 Central Standard Time Quillfeather, Odalys interaction

IMS0100002 Chat Closed Complete No Further Action

Short description: Direct deposit Work notes:

Opened for: Assigned At: Assignment group: Assigned to:

Marrowby, Will 2030-01-06 10:30:00 Live Chat Agents Fenwick, May

Transcript: [10:30] Agent, Virtual: Hello, how can I help you today?
[10:31] Marrowby, Will: will my direct deposit be paid? Ignatius helped me last week on UR0055501.
[10:32] Agent: Hello Will, my name is May. May I help you with that? I will check.

Related List Title: Table name:
"""

TERMS = {"Florbex Works": "[COMPANY]", "examplecorp": "[COMPANY]", "FXW": "[BUSINESS_UNIT]"}


def make_redactor(*documents: str, **overrides) -> Redactor:
    names = frozenset().union(*(find_names(text).all() for text in documents))
    vocabulary = build_vocabulary(list(documents), [REFERENCE], frozenset(), names)
    return Redactor(terms=TERMS, vocabulary=vocabulary, all_names=names, **overrides)


@pytest.fixture
def redacted_one() -> str:
    return make_redactor(CHAT_ONE, CHAT_TWO).redact(CHAT_ONE, "chat-001")


# --- names ------------------------------------------------------------------------------


def test_find_names_sorts_people_by_role():
    names = find_names(CHAT_ONE)
    assert names.teammates == {"Zephyrine, Calliope"}
    # The record's name, plus the first name the agent introduced themself with.
    assert names.agents == {"Brambleworth Tovin, Ignatius", "Ignatius"}
    assert names.others == {"Quillfeather, Odalys"}


def test_chat_without_an_assigned_agent_still_parses():
    text = "Zephyrine, Calliope 2030-01-05 09:30:00 Live Chat Agents\nTranscript: nothing\n"
    names = find_names(text)
    assert names.teammates == {"Zephyrine, Calliope"} and names.agents == frozenset()


def test_no_stated_name_survives_in_any_spelling(redacted_one):
    lowered = redacted_one.lower()
    for fragment in ("zephyrine", "calliope", "brambleworth", "tovin", "ignatius", "quillfeather"):
        assert fragment not in lowered


def test_names_get_role_placeholders(redacted_one):
    assert f"Hello my name is {AGENT_NAME} and I will be helping you today!" in redacted_one
    assert f"Thank you {TEAMMATE}." in redacted_one  # typed in capitals in the chat
    assert f"look into {TEAMMATE}'s case" in redacted_one  # possessive
    assert f"{PERSON} interaction" in redacted_one  # whoever exported the report


def test_speaker_labels_keep_roles_and_times_but_not_names(redacted_one):
    assert "[09:30] Virtual Agent: Hello, how can I help you today?" in redacted_one
    assert "[09:31] Teammate:" in redacted_one
    assert "[09:32] Agent:" in redacted_one
    assert "[09:36] System:" in redacted_one


def test_a_person_from_another_chat_is_redacted_too():
    redacted = make_redactor(CHAT_ONE, CHAT_TWO).redact(CHAT_TWO, "chat-002")
    assert "Ignatius" not in redacted
    assert f"{PERSON} helped me last week" in redacted


def test_a_name_that_is_also_an_ordinary_word_spares_ordinary_sentences():
    redactor = make_redactor(CHAT_ONE, CHAT_TWO)
    two = redactor.redact(CHAT_TWO, "chat-002")
    # Capitalised uses in the chat where Will and May take part are treated as the names...
    assert f"Hello {TEAMMATE}, my name is {AGENT_NAME}." in two
    assert "Marrowby" not in two and "Fenwick" not in two
    # ...lowercase uses are ordinary words...
    assert "[10:31] Teammate: will my direct deposit be paid?" in two
    assert "I will check." in two
    # ...and other chats keep "will" and "May" entirely.
    one = redactor.redact(CHAT_ONE, "chat-001")
    assert "I will be helping you today!" in one


def test_a_name_typed_in_lowercase_does_not_become_an_ordinary_word():
    chats = [f"{CHAT_ONE}\n[09:40] Zephyrine, Calliope: thanks, calliope here", CHAT_TWO]
    chats.append("Transcript: [08:00] Agent: calliope is a muse")
    names = find_names(chats[0]).all()
    vocabulary = build_vocabulary(chats, [REFERENCE], frozenset(), names)
    assert "calliope" not in vocabulary


def test_a_nickname_given_in_the_chat_is_treated_as_that_speakers_name():
    text = (
        "Marrowby, Josephine 2030-01-06 10:30:00 Live Chat Agents Fenwick, Katherine\n"
        "Transcript: [10:31] Marrowby, Josephine: hello this is Josie\n"
        "[10:32] Agent: Hello Josie, my name is Kat and I will help. This is your case.\n"
        "[10:33] Marrowby, Josephine: thank you kat\n"
    )
    names = find_names(text)
    assert "Josie" in names.teammates and "Kat" in names.agents
    redacted = make_redactor(text).redact(text, "chat-005")
    assert "josie" not in redacted.lower() and "kat" not in redacted.lower().replace("chat", "")
    assert f"Hello {TEAMMATE}, my name is {AGENT_NAME} and I will help." in redacted
    assert "This is your case." in redacted  # not an introduction


def test_a_short_name_is_never_replaced_inside_another_word():
    one = "Transcript: [09:00] Agent: Hello, this is Sol and I will help you today"
    two = "Transcript: [09:00] Agent: absolutely, the resolution will follow. Thank you SOL."
    redactor = make_redactor(one, two)
    assert f"this is {AGENT_NAME} and" in redactor.redact(one, "chat-012")
    redacted = redactor.redact(two, "chat-013")
    assert "absolutely, the resolution will follow." in redacted
    assert f"Thank you {PERSON}." in redacted


def test_a_rare_capitalised_word_in_the_reference_material_is_not_trusted():
    chat = "Transcript: [09:00] Agent: Please call Winslow about the Payvault portal."
    reference = REFERENCE + " Ask Winslow. " + "Open Payvault. " * 5
    vocabulary = build_vocabulary([chat], [reference], frozenset())
    redacted = Redactor(terms={}, vocabulary=vocabulary).redact(chat, "chat-006")
    assert "Winslow" not in redacted  # named once: could be a person
    assert "Payvault portal" in redacted  # named often: a system


def test_four_digit_numbers_are_removed_unless_they_are_years_or_money():
    text = "Transcript: [09:00] Agent: PIN 4821, last four 0042, year 2031, paid $1500 and 1,250.00 at 09:15"
    redacted = make_redactor(text).redact(text, "chat-007")
    assert "4821" not in redacted and "0042" not in redacted
    assert "year 2031, paid $1500 and 1,250.00 at 09:15" in redacted


# --- identifiers ------------------------------------------------------------------------


def test_contact_details_and_numbers_are_replaced(redacted_one):
    for secret in ("12345678", "calliope.z", "615-555-0142", "123-45-6789", "03/14/1988"):
        assert secret not in redacted_one
    for label in ("[NUMBER]", "[EMAIL]", "[PHONE]", "[SSN]", "[DATE]"):
        assert label in redacted_one


def test_phone_numbers_typed_with_typographic_hyphens_are_replaced():
    text = "Transcript: [09:00] Agent: please call 615\u2010555\u20100142 or 1\u2011866\u2011555\u20110199"
    redacted = make_redactor(text).redact(text, "chat-015")
    assert "please call [PHONE] or [PHONE]" in redacted


def test_an_email_typed_without_the_dot_in_its_domain_is_replaced():
    # Seen in real chats: the address is mistyped, and the name inside it is glued to
    # other letters, so neither the name list nor a strict email pattern catches it.
    text = "Transcript: [09:00] Agent: her contact is calliopezeph@examplecorpcom 615-555-0142"
    redacted = make_redactor(text).redact(text, "chat-016")
    assert "her contact is [EMAIL] [PHONE]" in redacted
    assert "calliopezeph" not in redacted and "examplecorpcom" not in redacted


def test_an_at_sign_that_is_not_an_address_is_kept():
    text = "Transcript: [09:00] Agent: type the @ symbol, then meet me @ noon"
    redacted = make_redactor(text).redact(text, "chat-017")
    assert "type the @ symbol, then meet me @ noon" in redacted


def test_links_and_record_ids(redacted_one):
    assert "sc_request.do" not in redacted_one and "0123456789abcdef" not in redacted_one
    assert "portal.examplecorp.com" not in redacted_one and "[URL]" in redacted_one
    # The case number keeps its prefix (the rubric checks for it) with invented digits.
    assert "(link: UR0000001)" in redacted_one
    assert "Ticket UR0000001 was created." in redacted_one
    assert "UR0055501" not in redacted_one and "IMS0100001" not in redacted_one
    assert "IMS0000001 Chat Closed Complete" in redacted_one


def test_knowledge_article_numbers_are_kept(redacted_one):
    assert "Please see KB0099999" in redacted_one


def test_the_same_record_gets_the_same_invented_number_in_every_chat():
    redactor = make_redactor(CHAT_ONE, CHAT_TWO)
    redactor.redact(CHAT_ONE, "chat-001")
    two = redactor.redact(CHAT_TWO, "chat-002")
    assert "last week on UR0000001." in two
    assert redactor.id_map["UR0055501"] == "UR0000001"
    assert redactor.id_map["IMS0100002"] == "IMS0000002"


def test_times_of_day_are_kept_for_the_response_time_criterion(redacted_one):
    assert "[DATE] 09:40:00" in redacted_one


def test_dates_written_with_a_month_name_are_replaced():
    text = (
        "Transcript:\npage 1\n[09:00] Agent: please see December 25, 1962 and 3rd of March 2031"
        " and Sept 4th. the team may call you in March, allow 30 days"
    )
    redacted = make_redactor(text).redact(text, "chat-014")
    assert "please see [DATE] and [DATE] and [DATE]." in redacted
    assert "the team may call you in March, allow 30 days" in redacted
    assert "page 1" not in redacted


def test_street_addresses_are_replaced_whole():
    text = (
        "Transcript: [09:00] Marrowby, Jo: this is 10422 NE 16th Terrace, Quillhaven FL 33101\n"
        "[09:01] Marrowby, Jo: please see 77 NE 3rd st. Quillhaven FL 33101-0042\n"
        "[09:02] Marrowby, Jo: or 9 Larkspur Lane\n"
        "[09:03] Agent: allow 7 to 10 business days and 2 pay cycles\n"
    )
    redacted = make_redactor(text).redact(text, "chat-010")
    assert "this is [ADDRESS]\n" in redacted
    assert "please see [ADDRESS]\n" in redacted
    assert "or [ADDRESS]\n" in redacted
    for leak in ("16th", "3rd", "Quillhaven", "33101", "Larkspur"):
        assert leak not in redacted
    assert "allow 7 to 10 business days and 2 pay cycles" in redacted


# --- organisation terms -----------------------------------------------------------------


def test_organisation_terms_are_replaced(redacted_one):
    assert "Florbex" not in redacted_one
    assert "for the [COMPANY] payroll team" in redacted_one


def test_short_terms_need_word_boundaries_long_terms_match_anywhere():
    redactor = Redactor(terms=TERMS, vocabulary={"the", "team", "said", "box", "fxwidget"})
    text = "the FXW team said MyExamplecorpPortal and fxwidget"
    redacted = redactor.redact(text, "chat-009")
    assert "the [BUSINESS_UNIT] team" in redacted
    assert "examplecorp" not in redacted.lower()
    assert "fxwidget" in redacted


# --- unknown words ----------------------------------------------------------------------


def test_unknown_capitalised_words_are_treated_as_proper_nouns(redacted_one):
    # A manager's name and a vendor that no list knows about.
    for word in ("Thaddeus", "Okonkwo", "Reyes", "Vexmoor"):
        assert word not in redacted_one
    assert f"My manager {UNKNOWN} {UNKNOWN} said" in redacted_one
    assert f"case with {UNKNOWN}." in redacted_one


def test_customer_typos_are_kept_but_unknown_lowercase_words_are_removed(redacted_one):
    assert "payrol was not recieved last week" in redacted_one  # near known words
    assert "zorblat" not in redacted_one


def test_agent_spelling_is_left_alone_because_the_rubric_grades_it():
    text = "Transcript: [09:00] Agent: I will chek the sistem qqzzx\n[09:01] Marrowby, Jo: qqzzx"
    redactor = make_redactor(text)
    redacted = redactor.redact(text, "chat-003")
    assert "[09:00] Agent: I will chek the sistem qqzzx" in redacted
    assert f"[09:01] Teammate: {UNKNOWN}" in redacted


def test_lowercase_rule_can_be_switched_off():
    text = "Transcript: [09:01] Marrowby, Jo: qqzzx"
    redacted = make_redactor(text, redact_unknown_lowercase=False).redact(text, "chat-004")
    assert "Teammate: qqzzx" in redacted


def test_guessed_removals_are_logged_for_human_review():
    redactor = make_redactor(CHAT_ONE, CHAT_TWO)
    redactor.redact(CHAT_ONE, "chat-001")
    assert ("chat-001", "customer", "zorblat") in redactor.review
    assert ("chat-001", "other", "Vexmoor") in redactor.review


def test_words_used_in_many_chats_and_contractions_are_ordinary():
    chats = [f"Transcript: [09:0{i}] Agent: Enjoy your day, I’ll check. Zyxgard" for i in range(4)]
    redactor = make_redactor(*chats)
    redacted = redactor.redact(chats[0], "chat-001")
    # "Enjoy" is never lowercase but is in four chats; "I’ll" is a contraction.
    assert "Agent: Enjoy your day, I’ll check." in redacted
    # Four chats is also the bar for an unknown capitalised word, so it survives here...
    assert "Zyxgard" in redacted
    # ...but not when it appears in fewer.
    few = make_redactor(*chats[:3]).redact(chats[0], "chat-001")
    assert "Zyxgard" not in few and "Enjoy" not in few


def test_word_files_add_lowercase_words_only():
    chat = "Transcript: [09:00] Marrowby, Jo: apparently nobody told Osric, ive called"
    prose = "apparently nobody told us. osric was here. Osric Osric Osric Osric Osric"
    names = find_names(chat).all() | {"Vantongeren, Osric"}
    vocabulary = build_vocabulary([chat], [REFERENCE], frozenset(), names, [prose])
    redacted = Redactor(terms={}, vocabulary=vocabulary, all_names=names).redact(chat, "chat-011")
    assert f"Teammate: apparently nobody told {PERSON}, ive called" in redacted
    assert "osric" not in vocabulary  # a known name stays a name


# --- document shape ---------------------------------------------------------------------


def test_trailing_related_lists_are_dropped(redacted_one):
    assert "Related List Title" not in redacted_one
    assert "Run By" not in redacted_one
    assert redacted_one.rstrip().endswith("if you are still there.")


def test_page_break_furniture_inside_a_long_chat_is_removed():
    text = (
        "Transcript: [09:00] Agent: Please allow me a moment\n\n"
        "Run By : Quillfeather, Odalys\n\n2030-01-05 10:00:00 Central Standard Time\n\n"
        "\x0cInteraction Details\n\npage 2\n\n"
        "[09:02] Agent: Thank you, see you Monday in March\n"
    )
    redacted = make_redactor(text).redact(text, "chat-008")
    assert "Run By" not in redacted and "page 2" not in redacted and "\x0c" not in redacted
    assert "[09:00] Agent: Please allow me a moment" in redacted
    # Days and months are ordinary words even though the reference never uses them.
    assert "[09:02] Agent: Thank you, see you Monday in March" in redacted


def test_header_fields_the_rubric_needs_are_kept(redacted_one):
    assert "Short description: Missing check Work notes:" in redacted_one
    assert f"- {AGENT_NAME} (Work notes) {TEAMMATE} is missing a check." in redacted_one


# --- leak check -------------------------------------------------------------------------


def test_redacted_output_passes_the_leak_check(redacted_one):
    redactor = make_redactor(CHAT_ONE, CHAT_TWO)
    assert find_leaks(redacted_one, redactor.all_names, TERMS, redactor.vocabulary) == {}


def test_leak_check_counts_what_it_finds_without_quoting_it():
    redactor = make_redactor(CHAT_ONE, CHAT_TWO)
    leaks = find_leaks(CHAT_ONE, redactor.all_names, TERMS, redactor.vocabulary)
    assert leaks["email"] == 1 and leaks["phone"] == 1 and leaks["long number"] == 1
    assert leaks["name"] >= 5 and leaks["organisation term"] == 2
    assert all(isinstance(count, int) for count in leaks.values())


# --- files and command line -------------------------------------------------------------


def write_docx(path, body: str, prolog: str = "") -> None:
    namespace = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    paragraphs = "".join(f"<w:p><w:r><w:t>{line}</w:t></w:r></w:p>" for line in body.splitlines())
    xml = f'<?xml version="1.0"?>{prolog}<w:document xmlns:w="{namespace}"><w:body>{paragraphs}</w:body></w:document>'
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", xml)


def test_read_text_reads_docx_paragraphs(tmp_path):
    path = tmp_path / "scripts.docx"
    write_docx(path, "Payroll\nDirect deposit")
    assert read_text(path) == "Payroll\nDirect deposit"


def test_read_text_refuses_xml_with_entity_declarations(tmp_path):
    path = tmp_path / "evil.docx"
    write_docx(path, "x", prolog='<!DOCTYPE d [<!ENTITY a "aaaa">]>')
    with pytest.raises(RedactionError, match="DTD"):
        read_text(path)


@pytest.fixture
def project(tmp_path):
    private = tmp_path / "private"
    (private / "extracted").mkdir(parents=True)
    (private / "extracted" / "IMS0100001.txt").write_text(CHAT_ONE, encoding="utf-8")
    (private / "extracted" / "IMS0100002.txt").write_text(CHAT_TWO, encoding="utf-8")
    write_docx(private / "scripts.docx", REFERENCE.strip())
    (private / "prose").mkdir()
    (private / "prose" / "a.txt").write_text("the manager said so", encoding="utf-8")
    config = private / "redaction.toml"
    config.write_text(
        """
[paths]
input_dir = "extracted"
output_dir = "redacted"
vocab_files = ["scripts.docx"]
word_files = ["prose/*.txt"]

[terms]
"Florbex Works" = "[COMPANY]"
"examplecorp" = "[COMPANY]"

[options]
allow_words = ["Vexmoor"]
extra_names = ["Okonkwo-Reyes, Thaddeus"]
""",
        encoding="utf-8",
    )
    return config


def test_command_line_writes_redacted_chats_and_private_maps(project, capsys):
    assert main(["--config", str(project)]) == 0

    private = project.parent
    one = (private / "redacted" / "chat-001.txt").read_text(encoding="utf-8")
    assert (private / "redacted" / "chat-002.txt").exists()
    assert "Calliope" not in one and "IMS0100001" not in one
    assert "case with Vexmoor." in one  # allowed word
    assert f"My manager {PERSON} said" in one  # extra name, replaced as a whole

    mapping = json.loads((private / "redaction_map.json").read_text(encoding="utf-8"))
    assert mapping["chats"] == {"IMS0100001": "chat-001", "IMS0100002": "chat-002"}
    assert mapping["record_ids"]["UR0055501"] == "UR0000001"
    assert "Zephyrine, Calliope" in mapping["names"]

    assert "zorblat" in (private / "redaction_review.txt").read_text(encoding="utf-8")

    out = capsys.readouterr().out
    assert "chats redacted        2" in out and "leak check            clean" in out
    # The console shows counts only, never what was removed.
    for secret in ("Calliope", "Zephyrine", "Ignatius", "Florbex", "zorblat", "12345678"):
        assert secret not in out


def test_rerun_removes_stale_output(project):
    main(["--config", str(project)])
    (project.parent / "extracted" / "IMS0100002.txt").unlink()
    main(["--config", str(project)])
    assert [path.name for path in (project.parent / "redacted").iterdir()] == ["chat-001.txt"]


def test_command_line_fails_when_something_leaks(project, capsys):
    # A config mistake: the "placeholder" still contains the term, and the words are allowed.
    text = project.read_text(encoding="utf-8")
    text = text.replace('"Florbex Works" = "[COMPANY]"', '"Florbex Works" = "Florbex Works Group"')
    text = text.replace('allow_words = ["Vexmoor"]', 'allow_words = ["Florbex", "Works", "Group"]')
    project.write_text(text, encoding="utf-8")
    assert main(["--config", str(project)]) == 1
    assert "LEAK CHECK FAILED" in capsys.readouterr().err


def test_config_errors_are_reported(tmp_path, capsys):
    assert main(["--config", str(tmp_path / "missing.toml")]) == 2
    bad = tmp_path / "bad.toml"
    bad.write_text("[paths]\ninput_dir = 'x'\n", encoding="utf-8")
    with pytest.raises(RedactionError, match="output_dir"):
        load_config(bad)
    empty = tmp_path / "empty.toml"
    (tmp_path / "in").mkdir()
    empty.write_text("[paths]\ninput_dir = 'in'\noutput_dir = 'out'\n", encoding="utf-8")
    assert main(["--config", str(empty)]) == 2
    assert "no .txt files" in capsys.readouterr().err


# --- reference documents ----------------------------------------------------------------


def write_xlsx(path, sheets: dict[str, list[list[str]]]) -> None:
    """A minimal workbook with shared strings, the way a spreadsheet program saves one."""
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    strings: list[str] = []
    with zipfile.ZipFile(path, "w") as archive:
        entries, relations = "", ""
        for number, (name, rows) in enumerate(sheets.items(), 1):
            body = ""
            for r, row in enumerate(rows, 1):
                cells = ""
                for c, value in enumerate(row):
                    if value == "":
                        continue
                    strings.append(value)
                    cells += f'<c r="{chr(65 + c)}{r}" t="s"><v>{len(strings) - 1}</v></c>'
                body += f'<row r="{r}">{cells}</row>'
            archive.writestr(
                f"xl/worksheets/sheet{number}.xml",
                f'<worksheet xmlns="{main}"><sheetData>{body}</sheetData></worksheet>',
            )
            entries += f'<sheet name="{name}" sheetId="{number}" r:id="rId{number}"/>'
            relations += f'<Relationship Id="rId{number}" Target="worksheets/sheet{number}.xml"/>'
        archive.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{main}" xmlns:r="{rel}"><sheets>{entries}</sheets></workbook>',
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels", f"<Relationships>{relations}</Relationships>"
        )
        items = "".join(f"<si><t>{value}</t></si>" for value in strings)
        archive.writestr("xl/sharedStrings.xml", f'<sst xmlns="{main}">{items}</sst>')


def test_read_text_reads_xlsx_rows_by_sheet(tmp_path):
    path = tmp_path / "matrix.xlsx"
    write_xlsx(path, {"Routing": [["Issue", "Contact"], ["Missing check", "", "Payroll"]]})
    assert read_text(path) == "## Routing\nIssue | Contact\nMissing check | Payroll"


@pytest.fixture
def project_with_reference(project):
    private = project.parent
    write_docx(
        private / "Florbex Works - Scripts.docx",
        "Missing check\n"
        "Ask the teammate to open Florbex Works and call 615-555-0199.\n"
        "Escalate to Ignatius or write to help@examplecorp.com on January 1.\n"
        "Plan 4821 pays in 2031. Then ask Wendeline Arkwright for form 1095.\n"
        "Go to Menu > Pay, then call the team.",
    )
    write_xlsx(
        private / "matrix.xlsx",
        {"FXW Routing": [["Issue", "Contact"], ["Pay ranges", "HR Partners>Osric Vantongeren"]]},
    )
    text = project.read_text(encoding="utf-8")
    text = text.replace(
        "[terms]",
        "[reference]\n"
        'output_dir = "reference_redacted"\n'
        "[reference.files]\n"
        'scripts = "Florbex Works - Scripts.docx"\n'
        'service_matrix = "matrix.xlsx"\n'
        "[[reference.mask]]\n"
        'file = "service_matrix"\n'
        "pattern = '(?<=>)[^|>\\n]+'\n"
        'replacement = " [PERSON]"\n\n'
        "[terms]\n"
        '"FXW" = "[BUSINESS_UNIT]"',
    )
    project.write_text(text, encoding="utf-8")
    return project


def test_reference_documents_are_redacted_into_neutrally_named_files(project_with_reference):
    assert main(["--config", str(project_with_reference)]) == 0
    out = project_with_reference.parent / "reference_redacted"
    assert sorted(path.name for path in out.iterdir()) == ["scripts.txt", "service_matrix.txt"]

    scripts = (out / "scripts.txt").read_text(encoding="utf-8")
    assert "open [COMPANY] and call [PHONE]." in scripts
    # A person known from the chat exports, and an email address.
    assert f"Escalate to {PERSON} or write to [EMAIL] on January 1." in scripts
    # Policy text keeps its dates and short numbers; nothing is removed by guesswork.
    assert "Plan 4821 pays in 2031." in scripts and "form 1095" in scripts
    assert UNKNOWN not in scripts
    assert "Go to Menu > Pay, then call the team." in scripts  # the mask is for one file

    matrix = (out / "service_matrix.txt").read_text(encoding="utf-8")
    assert (
        matrix
        == "## [BUSINESS_UNIT] Routing\nIssue | Contact\nPay ranges | HR Partners> [PERSON]\n"
    )


def test_possible_names_in_reference_documents_go_to_a_private_review_file(
    project_with_reference, capsys
):
    main(["--config", str(project_with_reference)])
    review = (project_with_reference.parent / "reference_review.txt").read_text(encoding="utf-8")
    assert "Wendeline Arkwright" in review
    assert "Missing check" not in review  # "check" is an ordinary word
    out = capsys.readouterr().out
    assert "reference files       2" in out and "possible names        1" in out
    assert "Wendeline" not in out


def test_reference_leaks_fail_the_run(project_with_reference, capsys):
    text = project_with_reference.read_text(encoding="utf-8")
    project_with_reference.write_text(
        text.replace('"Florbex Works" = "[COMPANY]"', '"Florbex Works" = "Florbex Works Group"'),
        encoding="utf-8",
    )
    assert main(["--config", str(project_with_reference)]) == 1
    assert "reference:scripts" in capsys.readouterr().err
