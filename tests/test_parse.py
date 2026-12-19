import pytest

from supplier_name_match.parse import legal_forms, parse_company_name


@pytest.mark.parametrize(
    "raw, core, form, country",
    [
        ("ACME Holdings (UK) Ltd.", "acme", "ltd", "GB"),
        ("Acme Ltd UK", "acme", "ltd", "GB"),
        ("Siemens Aktiengesellschaft", "siemens", "aktiengesellschaft", None),
        ("Bosch GmbH & Co. KG", "bosch", "gmbh co kg", None),
        ("Dupont S.A.R.L.", "dupont", "sarl", None),
        ("Tata Consultancy Services Pvt. Ltd.", "tata consultancy", "pvt ltd", None),
        ("Infosys Private Limited", "infosys", "private limited", "IN"),
        ("Equinor ASA", "equinor", "asa", "NO"),
        ("Orkla A/S", "orkla", "as", None),
        ("Acme L.L.C.", "acme", "llc", "US"),
        ("Toyota Co., Ltd.", "toyota", "co ltd", None),
        ("Renault SAS", "renault", "sas", "FR"),
        ("A.B.B. Group Holdings", "abb", None, None),
    ],
)
def test_parse(raw, core, form, country):
    p = parse_company_name(raw)
    assert p.core == core
    assert (p.legal_form.form if p.legal_form else None) == form
    assert p.country == country


def test_ambiguous_form_lists_candidate_countries():
    p = parse_company_name("Bosch GmbH")
    assert p.country is None
    assert p.countries == ("DE", "AT", "CH")


def test_all_descriptor_name_keeps_descriptors_as_core():
    p = parse_company_name("Industrial Solutions Ltd")
    assert p.core == "industrial solutions"
    assert p.descriptors == ()


def test_a_legal_form_alone_is_a_name():
    assert parse_company_name("Limited").core == "limited"


def test_two_letter_word_is_not_a_country_outside_parentheses():
    # "In" is a word here, not India.
    assert parse_company_name("Plug In Ltd").core == "plug in"


def test_non_country_parentheses_are_kept():
    assert parse_company_name("Acme (Bristol) Ltd").core == "acme bristol"


def test_table_has_mvp_countries():
    countries = {c for f in legal_forms().values() for c in f.countries}
    assert {"GB", "US", "FR", "DE", "NO", "IN"} <= countries


@pytest.mark.parametrize(
    "raw, form, country",
    [
        ("KAPA ZLÍN, spol. s r.o.", "spol sro", None),
        ("Energo IPT s.r.o.", "sro", None),
        ("Acme Sp. z o.o.", "sp zoo", "PL"),
        ("Acme Kft.", "kft", "HU"),
    ],
)
def test_central_european_forms(raw, form, country):
    p = parse_company_name(raw)
    assert p.legal_form.form == form
    assert p.country == country


def test_acronym_uses_descriptor_words_too():
    assert parse_company_name("International Business Machines Corporation").acronym == "ibm"
