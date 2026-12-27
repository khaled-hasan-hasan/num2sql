"""Reports are often written in Arabic about databases whose columns are in English.

Each line gives Arabic words and what a column or a value may be called in English.
"""

from functools import lru_cache

from .words import stem

WORDS = """
مبيعات بيع مباع مبيع بعنا باع باعت المباعة: sales sold revenue amount
إيراد إيرادات ايراد ايرادات دخل عوائد عائد: revenue income sales amount
ربح أرباح ارباح ربحية مكسب مكاسب: profit margin
هامش: margin profit
خسارة خسائر خسر: loss lost
تكلفة تكاليف كلفة كلف تكلف: cost
مصروف مصروفات مصاريف إنفاق انفاق أنفق انفق صرف اتصرف صرفت المنصرف: spent spending expense expenses actual cost
ميزانية موازنة ميزانيات الميزانيه: budget
مخطط المخطط خطة مستهدف هدف أهداف تارجت: plan planned target budget
فعلي الفعلي فعلية فعليا: actual spent
سعر أسعار اسعار تسعير: price rate
معدل معدلات: rate average
خصم خصومات تخفيض تخفيضات: discount
ضريبة ضرائب: tax vat
فاتورة فواتير: invoice bill
دفع مدفوع مدفوعات سداد دفعة دفعات دفعوا دفعت: paid payment
مستحق مستحقات متأخرات: due overdue
دين ديون مديونية: debt
رصيد أرصدة: balance
نقد نقدا كاش نقدي: cash
بطاقة كارت فيزا: card
راتب رواتب مرتب مرتبات أجر أجور: salary salaries pay wage
مكافأة مكافآت حوافز حافز بونص: bonus
بدل بدلات مزايا: benefits allowance
إضافي اضافي أوفرتايم اوفرتايم الاوفر تايم: overtime
قيمة قيم: value amount
مبلغ مبالغ: amount value
رسوم رسم عمولة عمولات: fee fees commission
اشتراك اشتراكات مشترك مشتركين: subscription subscriber
استرداد مسترد مستردة استرجاع: refund refunded
مرتجع مرتجعات إرجاع ارجاع: return returned returns refunded
عربون تأمين ايداع إيداع: deposit
قرض قروض: loan
فائدة فوائد: interest
تبرع تبرعات: donation donations
عميل عملاء زبون زبائن زباين: customer client customers
مستخدم مستخدمين مستخدمون: user users
زائر زوار زيارة زيارات: visitor visit visits
عضو أعضاء اعضاء عضوية: member membership
موظف موظفين موظفون الموظفين عمال عامل عمالة: employee staff worker
مورد موردين موردون: supplier vendor
شريك شركاء: partner
وكيل وكلاء وكالة وكالات: agent agency
سائق سائقين: driver
مريض مرضى مرضي: patient patients
طالب طلاب طلبة متدرب متدربين: student students trainee
مدرس مدرسين معلم معلمين: teacher instructor
طبيب أطباء اطباء دكتور دكاترة: doctor
مدير مديرين مدراء: manager
ضيف ضيوف نزيل نزلاء: guest guests
مشتري مشترين اشترى اشتروا شراء مشتريات: buyer purchase bought
بائع بائعين مندوب مناديب: seller salesperson rep
شخص أشخاص اشخاص فرد أفراد ناس: person people
رجل رجال ذكر ذكور: male man men
امرأة نساء سيدة سيدات أنثى إناث: female woman women
طفل أطفال اطفال: child children
طلب طلبات طلبية طلبيات أوردر اوردر أوردرات: order orders request
حجز حجوزات محجوز محجوزة: booking bookings reservation booked
مكالمة مكالمات اتصال اتصالات: call calls
تذكرة تذاكر: ticket tickets
شكوى شكاوى شكاوي: complaint complaints
توصيل تسليم: delivery delivered
شحن شحنة شحنات: shipping shipment shipped
سلم مسلم مسلمة وصل وصلت: delivered arrived
إلغاء الإلغاء إلغاءات الإلغاءات ملغي ملغى ملغية ملغاة اتلغى اتلغت ألغي ألغيت أُلغيت الغيت: cancelled canceled cancel cancellation cancellations
مكتمل مكتملة تم تمت منتهي: completed complete done
معلق معلقة: pending
متأخر متأخرة تأخير تأخر: late delayed delay
مرفوض مرفوضة: rejected
مقبول مقبولة معتمد: approved accepted
مفتوح مفتوحة: open
مغلق مغلقة مقفول: closed
نشط نشطة: active
جديد جديدة جدد: new
قديم قديمة: old
مكرر مكررة تكرار متكرر: duplicate repeated repeat
منتج منتجات: product products item
صنف أصناف اصناف سلعة سلع: item product category
فئة فئات تصنيف: category class segment
نوع أنواع انواع: type kind
ماركة ماركات علامة: brand
كمية كميات: quantity qty units
مخزون مخزن مخازن مستودع مستودعات: stock inventory warehouse
قطعة قطع وحدة وحدات: unit units piece quantity
وزن أوزان: weight
حجم أحجام مقاس مقاسات: size
لون ألوان: color colour
هاتف هواتف تليفون تليفونات موبايل موبايلات جوال جوالات: phone phones mobile
لابتوب لابتوبات لاب حاسوب حواسيب كمبيوتر: laptop laptops computer
تابلت تابلتات: tablet tablets
كاميرا كاميرات: camera cameras
سماعة سماعات: headphones headphone
ملابس هدوم: clothes clothing
أحذية احذية جزم: shoes
طعام أكل اكل أغذية وجبة وجبات: food meal
مشروب مشروبات: drink drinks beverage
دواء أدوية ادوية: medicine drug
كتاب كتب: book books
سيارة سيارات عربية عربيات: car cars vehicle
أثاث اثاث: furniture
مدينة مدن: city cities
دولة دول بلد بلاد: country countries
منطقة مناطق إقليم: region area zone
محافظة محافظات: governorate province state
فرع فروع: branch branches store
متجر متاجر محل محلات معرض معارض: store shop shops
مكتب مكاتب: office
مستشفى مستشفيات عيادة عيادات: hospital clinic
مدرسة مدارس: school
فندق فنادق: hotel hotels
منتجع منتجعات: resort
مطار مطارات: airport
قناة قنوات: channel channels
أونلاين اونلاين إلكتروني الكتروني إنترنت انترنت النت: online web internet
موقع مواقع: website site web location
تطبيق تطبيقات: app application
مباشر مباشرة المباشرة: direct
مجموعة مجموعات جروب جروبات: group groups
سفر رحلة رحلات: travel trip trips flight
مصدر مصادر: source
حملة حملات: campaign campaigns
إعلان إعلانات اعلان اعلانات: ad ads advertising
تسويق: marketing
قسم أقسام اقسام إدارة ادارة إدارات: department section dept
شرطة الشرطة: police
مطافي إطفاء اطفاء مطافئ حريق: fire
مكتبة مكتبات: library
صحة الصحة صحي: health
تعليم: education
نقل مواصلات: transport transportation
حدائق: parks
حضور: attendance attended
غياب: absence absent
إجازة إجازات اجازة: leave vacation
امتحان امتحانات اختبار اختبارات: exam exams test
نتيجة نتائج: result results
درجة درجات: score grade degree
نجح ناجح ناجحين نجاح: passed pass success
رسب راسب راسبين رسوب: failed fail
دورة دورات كورس كورسات: course courses
تدريب: training
عمر أعمار سن: age
جنس النوع: gender sex
ليلة ليالي ليال: night nights
ساعة ساعات: hour hours
دقيقة دقائق: minute minutes
أسبوع اسبوع أسابيع: week weeks
تاريخ: date
يوم أيام ايام: day days
شهر شهور أشهر اشهر: month months
سنة سنين سنوات عام أعوام: year years
ربع أرباع: quarter
صيف: summer
شتاء: winter
محلي محلية: local domestic
دولي دولية خارجي خارجية: international foreign abroad
حكومي حكومية: government public
خاص خاصة: private
مجاني مجانا: free
مسدد: paid
وصول الوصول: arrival arrived
مغادرة: departure
إقامة اقامة أقام أقاموا فضل: stayed stay
عدد أعداد: count number
أمريكا امريكا أمريكية الولايات: usa united states
بريطانيا إنجلترا انجلترا المملكة: united kingdom uk britain england
فرنسا: france
ألمانيا المانيا: germany
إيطاليا ايطاليا: italy
إسبانيا اسبانيا: spain
البرتغال: portugal
تركيا: turkey
الصين: china
الهند: india
اليابان: japan
مصر: egypt
السعودية: saudi arabia ksa
الإمارات الامارات: uae emirates
الكويت: kuwait
قطر: qatar
البحرين: bahrain
عمان: oman amman
الأردن الاردن: jordan
العراق: iraq
لبنان: lebanon
سوريا: syria
فلسطين: palestine
اليمن: yemen
هولندا الهولندي: netherlands holland
أيرلندا ايرلندا إيرلندا: ireland
بلجيكا: belgium
سويسرا: switzerland
السويد: sweden
النرويج: norway
الدنمارك: denmark
فنلندا: finland
النمسا: austria
بولندا: poland
اليونان: greece
قبرص: cyprus
مالطا: malta
التشيك: czech
المجر: hungary
رومانيا: romania
أوكرانيا اوكرانيا: ukraine
روسيا: russia
كندا: canada
المكسيك: mexico
البرازيل: brazil
الأرجنتين الارجنتين: argentina
أستراليا استراليا: australia
سنغافورة: singapore
ماليزيا: malaysia
إندونيسيا اندونيسيا: indonesia
تايلاند: thailand
فيتنام: vietnam
كوريا: korea
باكستان: pakistan
إيران ايران: iran
إسرائيل اسرائيل: israel
نيجيريا: nigeria
كينيا: kenya
إثيوبيا اثيوبيا: ethiopia
تونس: tunisia
الجزائر: algeria
المغرب: morocco
أوروبا اوروبا: europe
أفريقيا افريقيا: africa
آسيا اسيا: asia
ليبيا: libya
السودان: sudan
تونس: tunisia tunis
الجزائر: algeria algiers
المغرب: morocco
القاهرة: cairo
الجيزة: giza
الإسكندرية الاسكندرية اسكندرية إسكندرية: alexandria
طنطا: tanta
المنصورة: mansoura
أسيوط اسيوط: assiut asyut
أسوان اسوان: aswan
الأقصر الاقصر: luxor
المنيا: minya
السويس: suez
بورسعيد: port said
الإسماعيلية الاسماعيلية: ismailia
الرياض: riyadh
جدة: jeddah
الدمام: dammam
مكة: makkah mecca
دبي: dubai
الشارقة: sharjah
الدوحة: doha
بيروت: beirut
بغداد: baghdad
"""


@lru_cache(1)
def _table() -> dict[str, tuple[str, ...]]:
    out: dict[str, tuple[str, ...]] = {}
    for line in WORDS.strip().splitlines():
        arabic, meant = line.split(":")
        for w in arabic.split():
            out[stem(w)] = tuple(dict.fromkeys(out.get(stem(w), ()) + tuple(meant.split())))
    return out


@lru_cache(50_000)
def english(w: str) -> tuple[str, ...]:
    """English words for an Arabic one. Knows "and", "for" and "with" in front, and "our", "their" and plurals behind."""
    if not "\u0600" <= w[:1] <= "\u06ff":
        return ()
    t, s = _table(), stem(w)
    shorter = [s] + [stem(s[1:]) for p in "وفبلك" if s.startswith(p) and len(s) > 3]
    shorter += [x[: -len(e)] for x in shorter for e in ("نا", "ها", "هم", "ات", "ين", "ون", "ه", "ي", "ا") if x.endswith(e) and len(x) - len(e) >= 3]
    shorter += [x[:-1] + "ه" for x in shorter if x.endswith("ت") and len(x) >= 4]  # "ميزانيتها", its budget, is "ميزانية" and "ها"
    return next((t[x] for x in shorter if x in t), ())
