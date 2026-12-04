use super::*;

/// Part of 3.5's prompt_dictionary, its ids as the release gives them.
fn prompts() -> Prompts {
    let dictionary = [
        ("auto", 101),
        ("de", 9),
        ("de-DE", 9),
        ("en", 0),
        ("en-GB", 1),
        ("en-US", 0),
        ("ja-JA", 10),
        ("ja-JP", 10),
        ("zh-CN", 4),
        ("zh-TW", 5),
        ("sr-RS", 72),
        ("sr-SR", 73),
    ];
    Prompts {
        count: 128,
        intermediate: 2048,
        default: 101,
        dictionary: dictionary
            .iter()
            .map(|&(k, id)| (k.to_owned(), id))
            .collect(),
    }
}

/// Step 1: the locale as given, ignoring case.
#[test]
fn a_locale_the_dictionary_holds_is_its_id() {
    let p = prompts();
    for (locale, id) in [
        ("de-DE", 9),
        ("en-GB", 1),
        ("EN-us", 0),
        ("auto", 101),
        ("de", 9),
    ] {
        assert_eq!(p.id(locale), Some(id), "{locale}");
    }
}

/// Step 2: a locale the dictionary lacks takes its language where the
/// dictionary holds it bare.
#[test]
fn a_locale_the_dictionary_lacks_takes_its_bare_language() {
    let p = prompts();
    assert_eq!(p.id("de-AT"), Some(9));
    assert_eq!(p.id("en-AU"), Some(0));
    assert_eq!(p.id("ja-XX"), None, "ja is held only in locales");
}

/// Step 3: a bare language held only in locales takes their id where they
/// share one, and zh takes zh-CN's where they differ.
#[test]
fn a_bare_language_held_only_in_locales_takes_theirs() {
    let p = prompts();
    assert_eq!(p.id("ja"), Some(10));
    assert_eq!(p.id("JA"), Some(10));
    assert_eq!(p.id("zh"), Some(4));
    assert_eq!(p.id("sr"), None, "differing ids and no preferred locale");
}

/// Step 4: anything else is None, for the protocol's own refusal.
#[test]
fn anything_else_is_none() {
    let p = prompts();
    for locale in ["xx", "xx-YY", "", "-", "de_DE"] {
        assert_eq!(p.id(locale), None, "{locale:?}");
    }
}
