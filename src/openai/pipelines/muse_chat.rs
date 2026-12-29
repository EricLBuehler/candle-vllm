//! Muse emits a recipient header before each assistant message. Translate
//! self messages to the engine's reasoning markers before tool parsing.

#[derive(Default)]
pub(crate) struct RecipientDecoder {
    header: String,
    in_body: bool,
    reasoning: bool,
}

impl RecipientDecoder {
    pub(crate) fn push(&mut self, text: &str) -> String {
        if text == "<|eom|>" || text == "<|eot|>" || text == "<|end_of_text|>" {
            let end = if self.reasoning { "</think>" } else { "" };
            *self = Self::default();
            return end.into();
        }
        if self.in_body {
            return text.into();
        }
        if text == "<|start|>" {
            self.header.clear();
            return String::new();
        }
        if text == "<|message|>" {
            self.in_body = true;
            self.reasoning = matches!(self.header.trim(), "to=self" | "assistant to=self");
            self.header.clear();
            return if self.reasoning {
                "<think>".into()
            } else {
                String::new()
            };
        }
        self.header.push_str(text);
        // Preserve raw completions that do not start with a recipient header.
        let prefix = self.header.trim_start();
        if ["to=", "assistant to="]
            .iter()
            .any(|p| p.starts_with(prefix) || prefix.starts_with(p))
        {
            String::new()
        } else {
            self.in_body = true;
            std::mem::take(&mut self.header)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fragmented_recipients_keep_message_boundaries() {
        let mut decoder = RecipientDecoder::default();
        let result: String = [
            " to",
            "=",
            "self",
            "<|message|>",
            "a",
            "<|eom|>",
            "<|start|>",
            "assistant",
            " to=user",
            "<|message|>",
            "b",
            "<|eot|>",
        ]
        .iter()
        .map(|t| decoder.push(t))
        .collect();
        assert_eq!(result, "<think>a</think>b");
        assert_eq!(decoder.push("raw"), "raw");
    }
}
