//! A release's language prompts:
//! the prompt ids its `prompt_dictionary` gives each language, and the
//! lookup a stream's language goes through.

/// Where a bare language's locales hold different prompt ids, the one it
/// takes (`Prompts::id`).
const PREFERRED: [(&str, &str); 1] = [("zh", "zh-CN")];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prompts {
    /// `num_prompts`: the one-hot's width.
    pub count: usize,
    /// `prompt_intermediate_size`: the projector's hidden width.
    pub intermediate: usize,
    /// `default_prompt_id`, which a stream without a language takes.
    pub default: u32,
    /// `prompt_dictionary`, its keys as the release writes them.
    pub dictionary: Vec<(String, u32)>,
}

impl Prompts {
    /// `locale`'s prompt id, ignoring case: the locale as given; else its
    /// language, where the dictionary holds it bare; else, for a bare
    /// language the dictionary holds only in locales, their id where they
    /// share one or the preferred locale's; else None.
    pub fn id(&self, locale: &str) -> Option<u32> {
        let exact = |key: &str| {
            self.dictionary
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(key))
                .map(|&(_, id)| id)
        };
        if let Some(id) = exact(locale) {
            return Some(id);
        }
        if let Some((language, _)) = locale.split_once('-') {
            return exact(language);
        }
        let mut ids: Vec<u32> = self
            .dictionary
            .iter()
            .filter(|(k, _)| {
                k.split_once('-')
                    .is_some_and(|(l, _)| l.eq_ignore_ascii_case(locale))
            })
            .map(|&(_, id)| id)
            .collect();
        ids.sort_unstable();
        ids.dedup();
        match ids[..] {
            [] => None,
            [one] => Some(one),
            _ => PREFERRED
                .iter()
                .find(|(l, _)| l.eq_ignore_ascii_case(locale))
                .and_then(|(_, preferred)| exact(preferred)),
        }
    }
}

#[cfg(test)]
mod tests;
