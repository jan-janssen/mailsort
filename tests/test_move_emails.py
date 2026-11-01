"""
Regression tests for how AbstractMailBox._move_emails() translates folder names to label ids.

Kept separate from tests/test_mail_base.py so the fix it guards can be reviewed on its own.
"""

from unittest import TestCase

from tests.test_mail_base import _make_prediction, _StubMailBox


class MoveEmailsLabelIdTest(TestCase):
    def test_move_emails_compares_ids_not_names(self):
        # A backend whose label ids differ from the folder display names (e.g. Gmail) used to
        # look like it always needed to move a message that already sat in its recommended
        # folder, because a display name was compared against an id - the two never matched.
        # Both sides must be compared (and passed on) as ids.
        mailbox = _StubMailBox(label_dict_fixture={"Inbox": "F1", "Spam": "F2"})
        prediction_lst = [
            _make_prediction("id1", recommended_folder="Inbox"),
            _make_prediction("id2", recommended_folder="Spam"),
        ]

        moved_lst = mailbox._move_emails(
            prediction_lst=prediction_lst, label_to_ignore="Inbox"
        )

        # id1's target id (F1) equals the source id (F1), so it is left alone; id2 is moved to
        # the translated target id (F2), not the display name "Spam".
        self.assertEqual(mailbox.modify_calls, [("id2", ["F1"], ["F2"])])
        self.assertEqual(moved_lst, [("id2", "Spam")])
